package lightrag.services

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import lightrag.core.Constants
import lightrag.operate.EntityExtractionResult
import lightrag.operate.GraphMergeText
import lightrag.operate.RelationExtractionResult
import lightrag.operate.deleteRelationVectors
import lightrag.operate.entityVectorId
import lightrag.operate.graphSources
import lightrag.operate.hasManualContribution
import lightrag.operate.mergeNodesAndEdges
import lightrag.operate.relationKey
import lightrag.operate.trackedSourcesForRecord
import lightrag.operate.writeSources
import lightrag.utils.computeMd5

private const val MANIFEST = "document_contributions"

@Serializable
internal data class DocumentManifest(
    val chunks: List<String>,
    val nodes: Map<String, List<EntityExtractionResult>> = emptyMap(),
    val edges: Map<String, List<RelationExtractionResult>> = emptyMap(),
    val graphPurged: Boolean = false,
    val extractionComplete: Boolean = false,
    val graphMutationStarted: Boolean? = null,
    val positionalChunkIds: Boolean = false,
    val chunkHashes: List<String> = emptyList(),
)

internal fun Map<String, Any>.withManifest(manifest: DocumentManifest): Map<String, Any> =
    this + (MANIFEST to Json.encodeToString(manifest))

internal suspend fun StorageManager.writeManifest(
    docId: String,
    doc: Map<String, Any>,
    manifest: DocumentManifest,
) {
    val previous = fullDocs.getById(docId)
    try {
        fullDocs.upsert(mapOf(docId to doc.withManifest(manifest)))
        fullDocs.indexDoneCallback()
    } catch (e: Exception) {
        if (previous != null) restoreAfterFailure(e) { fullDocs.upsert(mapOf(docId to previous)) }
        throw e
    }
}

internal fun Map<String, Any>.manifest(): DocumentManifest? =
    (get(MANIFEST) as? String)?.let {
        val stored = Json.decodeFromString<DocumentManifest>(it)
        stored.copy(
            edges =
                stored.edges.values
                    .flatten()
                    .groupBy { edge -> relationKey(edge.srcId, edge.tgtId) },
        )
    }

private fun DocumentManifest.relationPairs(): List<List<String>> =
    edges.values
        .map { entries ->
            val edge = entries.first()
            listOf(edge.srcId, edge.tgtId).sorted()
        }.sortedWith(compareBy({ it[0] }, { it[1] }))

private fun DocumentManifest.entityNames(): Set<String> = nodes.keys + relationPairs().flatten()

internal suspend fun StorageManager.writeRecoveryAnchors(
    docId: String,
    manifest: DocumentManifest,
) {
    val entities = manifest.entityNames().sorted()
    val relations = manifest.relationPairs()
    fullEntities.upsert(mapOf(docId to mapOf("entity_names" to entities, "count" to entities.size)))
    fullRelations.upsert(mapOf(docId to mapOf("relation_pairs" to relations, "count" to relations.size)))
    // Partial anchors can outlive a failed commit. The already durable manifest
    // still names the whole attempt, and retry rewrites both anchors.
    fullEntities.indexDoneCallback()
    fullRelations.indexDoneCallback()
}

private suspend fun StorageManager.recoveryCandidates(
    docId: String,
    manifest: DocumentManifest,
): Set<String> {
    val names = fullEntities.getById(docId)?.get("entity_names")
    val pairs = fullRelations.getById(docId)?.get("relation_pairs")
    val expectedNames = manifest.entityNames()
    if ((names != null && (names as? List<*>)?.toSet() != expectedNames) ||
        (pairs != null && pairs != manifest.relationPairs())
    ) {
        throw MissingContributionException("Recovery anchors disagree with the contribution manifest for $docId")
    }
    // Legacy documents and interrupted anchor writes have the same candidates
    // in the write-ahead manifest, including the implicit relation endpoints.
    return expectedNames
}

internal suspend fun StorageManager.purgeDocument(
    docId: String,
    summary: GraphMergeText? = null,
): Map<String, String> {
    val doc = fullDocs.getById(docId)
    val status = docStatusStorage.getById(docId)
    if (doc == null && status == null) return mapOf("status" to "not_found", "doc_id" to docId)
    val manifest =
        doc?.manifest()
            ?: return mapOf("status" to "conflict", "doc_id" to docId, "message" to "Document contribution manifest is missing")

    if (!manifest.graphPurged) {
        try {
            val candidates = recoveryCandidates(docId, manifest)
            if (manifest.graphMutationStarted != false) purgeGraph(manifest, candidates, summary)
        } catch (e: MissingContributionException) {
            return mapOf("status" to "conflict", "doc_id" to docId, "message" to e.message.orEmpty())
        }
        // Keep the manifest until chunk and status removal are durable. A retry can
        // skip graph reconstruction once this marker is durable.
        writeManifest(docId, doc, manifest.copy(graphPurged = true))
    }
    chunksVdb.delete(manifest.chunks)
    chunksVdb.indexDoneCallback()
    textChunks.delete(manifest.chunks)
    textChunks.indexDoneCallback()
    fullEntities.delete(listOf(docId))
    fullRelations.delete(listOf(docId))
    fullEntities.indexDoneCallback()
    fullRelations.indexDoneCallback()
    docStatusStorage.delete(listOf(docId))
    docStatusStorage.indexDoneCallback()
    try {
        fullDocs.delete(listOf(docId))
        fullDocs.indexDoneCallback()
    } catch (e: Exception) {
        restoreAfterFailure(e) { fullDocs.upsert(mapOf(docId to doc.withManifest(manifest.copy(graphPurged = true)))) }
        throw e
    }
    return mapOf("status" to "success", "doc_id" to docId)
}

private suspend fun restoreAfterFailure(
    failure: Exception,
    restore: suspend () -> Unit,
) {
    kotlinx.coroutines.withContext(kotlinx.coroutines.NonCancellable) {
        runCatching { restore() }.exceptionOrNull()?.let {
            if (it !== failure) failure.addSuppressed(it)
        }
    }
}

private class MissingContributionException(
    message: String,
) : IllegalStateException(message)

private suspend fun StorageManager.purgeGraph(
    manifest: DocumentManifest,
    candidateEntities: Set<String>,
    summary: GraphMergeText?,
) {
    val graph = chunkEntityRelationGraph
    val removedIds = manifest.chunks.toSet()
    val ownerByChunk = mutableMapOf<String, DocumentManifest>()

    suspend fun owner(id: String): DocumentManifest =
        ownerByChunk[id] ?: run {
            val docId = textChunks.getById(id)?.get("full_doc_id") as? String
            val owner =
                docId?.let { fullDocs.getById(it)?.manifest() }
                    ?: throw MissingContributionException("Missing surviving graph contribution for chunk $id")
            ownerByChunk[id] = owner
            owner
        }

    // Admin rename/merge can move graph records without updating older manifests.
    // Check authoritative tracking as well as the graph projection before deleting carriers.
    for (node in graph.getAllNodes()) {
        val name = (node["entity_id"] ?: node["id"]) as? String ?: continue
        if (name !in candidateEntities && entityChunks.trackedSourcesForRecord(name, node).any { it in removedIds }) {
            throw MissingContributionException("Graph contributions changed since ingestion")
        }
    }
    for (edge in graph.getAllEdges()) {
        val src = edge["source"] as? String ?: continue
        val tgt = edge["target"] as? String ?: continue
        val key = relationKey(src, tgt)
        if (key !in manifest.edges && relationChunks.trackedSourcesForRecord(key, edge).any { it in removedIds }) {
            throw MissingContributionException("Graph contributions changed since ingestion")
        }
    }

    // Resolve surviving contributions before mutating any graph records.
    val survivingNodes = mutableMapOf<String, List<EntityExtractionResult>>()
    val survivingEdges = mutableMapOf<String, List<RelationExtractionResult>>()
    val obsoleteNodes = mutableListOf<String>()
    val obsoleteEdges = mutableListOf<Pair<String, String>>()
    val nodeSources = mutableMapOf<String, List<String>>()
    val edgeSources = mutableMapOf<String, List<String>>()
    for (name in candidateEntities) {
        val node = graph.getNode(name)
        val sources = entityChunks.trackedSourcesForRecord(name, node)
        refuseUnrecoverableManualContribution(node, sources, removedIds)
        val remaining = sources.filterNot { it in removedIds }
        val sourceFreePlaceholder = sources.isEmpty() && node?.get("purge_placeholder") == "true" && !node.hasManualContribution()
        if (!sourceFreePlaceholder && sources.none { it in removedIds } &&
            node?.get("source_id").graphSources().none { it in removedIds }
        ) {
            continue
        }
        nodeSources[name] = remaining
        if (remaining.isEmpty()) {
            obsoleteNodes.add(name)
            continue
        }
        val explicit = mutableListOf<EntityExtractionResult>()
        val endpoints = mutableListOf<EntityExtractionResult>()
        val selected =
            sourceLimits.visible(remaining, relation = false).ifEmpty {
                listOf(remaining.firstOrNull { id -> owner(id).nodes[name].orEmpty().any { it.sourceId == id } } ?: remaining.first())
            }
        for (id in selected) {
            val contribution = owner(id)
            val nodes = contribution.nodes[name].orEmpty().filter { it.sourceId == id }
            if (nodes.isNotEmpty()) {
                explicit.addAll(nodes)
                continue
            }
            val edge =
                contribution.edges.values
                    .asSequence()
                    .flatten()
                    .firstOrNull { it.sourceId == id && (it.srcId == name || it.tgtId == name) }
                    ?: throw MissingContributionException("Missing entity contribution for $name in chunk $id")
            endpoints.add(EntityExtractionResult(name, "UNKNOWN", edge.description, id, edge.filePath, edge.timestamp))
        }
        survivingNodes[name] = explicit.ifEmpty { endpoints }
    }
    for ((key, entries) in manifest.edges) {
        val first = entries.first()
        val (src, tgt) = listOf(first.srcId, first.tgtId).sorted()
        val edge = graph.getEdge(src, tgt)
        val sources = relationChunks.trackedSourcesForRecord(key, edge)
        refuseUnrecoverableManualContribution(edge, sources, removedIds)
        if (sources.none { it in removedIds } && edge?.get("source_id").graphSources().none { it in removedIds }) continue
        val remaining = sources.filterNot { it in removedIds }
        edgeSources[key] = remaining
        if (remaining.isEmpty()) {
            obsoleteEdges.add(src to tgt)
        } else {
            survivingEdges[key] =
                sourceLimits.visible(remaining, relation = true).ifEmpty { remaining.take(1) }.flatMap { id ->
                    owner(id).edges[key].orEmpty().filter { it.sourceId == id }.ifEmpty {
                        throw MissingContributionException("Missing relation contribution for $key in chunk $id")
                    }
                }
        }
    }

    mergeNodesAndEdges(
        survivingNodes,
        survivingEdges,
        graph,
        entitiesVdb,
        relationshipsVdb,
        mergeExisting = false,
        describe = { type, name, fragments ->
            summary?.describe(type, name, fragments) ?: fragments.joinToString(Constants.GRAPH_FIELD_SEP)
        },
        embeddingContent = { summary?.forEmbedding(it) ?: it },
        sourceLimits = sourceLimits,
        rebuiltEntitySources = nodeSources,
        rebuiltRelationSources = edgeSources,
    )
    for ((src, tgt) in obsoleteEdges) {
        relationshipsVdb.deleteRelationVectors(src, tgt)
        graph.removeEdges(listOf(src to tgt))
    }
    for (name in obsoleteNodes) {
        entitiesVdb.delete(listOf(entityVectorId(name), computeMd5(name)))
        if (graph.getNodeEdges(name).orEmpty().isEmpty()) {
            graph.deleteNode(name)
        } else {
            // A surviving relation still needs the vertex.
            graph.upsertNode(
                name,
                mapOf(
                    "entity_id" to name,
                    "entity_type" to "UNKNOWN",
                    "description" to "",
                    "source_id" to "",
                    "file_path" to "",
                    "description_fragments" to "[]",
                    "description_digest" to "",
                    "purge_placeholder" to "true",
                ),
            )
        }
    }

    // Retain the old attribution until the graph and vector changes commit.
    // If they fail or the process exits, a retry can still account for every removed source.
    graph.indexDoneCallback()
    entitiesVdb.indexDoneCallback()
    relationshipsVdb.indexDoneCallback()
    relationChunks.writeSources(edgeSources)
    entityChunks.writeSources(nodeSources)
}

private fun refuseUnrecoverableManualContribution(
    record: Map<String, String>?,
    sources: List<String>,
    removedIds: Set<String>,
) {
    if (sources.any { it in removedIds } && record.hasManualContribution()) {
        throw MissingContributionException("Cannot reconstruct the manual contribution from the document manifest")
    }
}
