package lightrag.services

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import lightrag.core.Constants
import lightrag.operate.EntityExtractionResult
import lightrag.operate.GraphMergeText
import lightrag.operate.RelationExtractionResult
import lightrag.operate.deleteLegacyRelationIndex
import lightrag.operate.mergeNodesAndEdges
import lightrag.operate.relationKey
import lightrag.utils.computeMd5

private const val MANIFEST = "document_contributions"

@Serializable
internal data class DocumentManifest(
    val chunks: List<String>,
    val nodes: Map<String, List<EntityExtractionResult>> = emptyMap(),
    val edges: Map<String, List<RelationExtractionResult>> = emptyMap(),
    val graphPurged: Boolean = false,
    val extractionComplete: Boolean = false,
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
            purgeGraph(manifest, summary)
        } catch (e: MissingContributionException) {
            return mapOf("status" to "conflict", "doc_id" to docId, "message" to e.message.orEmpty())
        }
        chunkEntityRelationGraph.indexDoneCallback()
        entitiesVdb.indexDoneCallback()
        relationshipsVdb.indexDoneCallback()
        fullEntities.indexDoneCallback()
        fullRelations.indexDoneCallback()
        // Keep the manifest until chunk and status removal are durable. A retry can
        // skip graph reconstruction once this marker is durable.
        writeManifest(docId, doc, manifest.copy(graphPurged = true))
    }
    chunksVdb.delete(manifest.chunks)
    chunksVdb.indexDoneCallback()
    textChunks.delete(manifest.chunks)
    textChunks.indexDoneCallback()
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
    // Refuse such a purge before removing any carrier.
    if (removedIds.isNotEmpty()) {
        val nodeMoved =
            graph.getAllNodes().any { node ->
                node.realSources().any { it in removedIds } && (node["entity_id"] ?: node["id"]) !in manifest.nodes
            }
        val edgeMoved =
            graph.getAllEdges().any { edge ->
                val endpoints = listOf(edge["source"], edge["target"]).filterIsInstance<String>()
                edge.realSources().any { it in removedIds } &&
                    (endpoints.size != 2 || relationKey(endpoints[0], endpoints[1]) !in manifest.edges)
            }
        if (nodeMoved || edgeMoved) throw MissingContributionException("Graph contributions changed since ingestion")
    }

    // Resolve all surviving evidence before the first graph mutation.
    val survivingNodes = mutableMapOf<String, List<EntityExtractionResult>>()
    val obsoleteNodes = mutableListOf<String>()
    for (name in manifest.nodes.keys) {
        val node = graph.getNode(name)
        val sources = node.realSources()
        refuseUnrecoverableManualContribution(node, sources, removedIds)
        val remaining = sources.filterNot { it in removedIds }
        if (remaining.isEmpty()) {
            if (node == null || sources.any { it in removedIds } || node["purge_placeholder"] == "true") obsoleteNodes.add(name)
        } else {
            survivingNodes[name] =
                remaining.flatMap { id ->
                    owner(id).nodes[name].orEmpty().filter { it.sourceId == id }.ifEmpty {
                        throw MissingContributionException("Missing entity contribution for $name in chunk $id")
                    }
                }
        }
    }
    val survivingEdges = mutableMapOf<String, List<RelationExtractionResult>>()
    val obsoleteEdges = mutableListOf<Pair<String, Pair<String, String>>>()
    for ((key, entries) in manifest.edges) {
        val first = entries.first()
        val (src, tgt) = listOf(first.srcId, first.tgtId).sorted()
        val edge = graph.getEdge(src, tgt)
        val sources = edge.realSources()
        refuseUnrecoverableManualContribution(edge, sources, removedIds)
        val remaining = sources.filterNot { it in removedIds }
        if (remaining.isEmpty()) {
            if (edge == null || edge.realSources().any { it in removedIds }) obsoleteEdges.add(key to (src to tgt))
        } else {
            survivingEdges[key] =
                remaining.flatMap { id ->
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
        fullEntities,
        fullRelations,
        mergeExisting = false,
        describe = { type, name, fragments ->
            summary?.describe(type, name, fragments) ?: fragments.joinToString(Constants.GRAPH_FIELD_SEP)
        },
        embeddingContent = { summary?.forEmbedding(it) ?: it },
    )
    for ((key, pair) in obsoleteEdges) {
        deleteLegacyRelationIndex(pair.first, pair.second, relationshipsVdb, fullRelations)
        relationshipsVdb.delete(listOf(computeMd5(key)))
        fullRelations.delete(listOf(key))
        graph.removeEdges(listOf(pair))
    }
    for (name in obsoleteNodes) {
        if (graph.getNodeEdges(name).orEmpty().isEmpty()) {
            entitiesVdb.delete(listOf(computeMd5(name)))
            fullEntities.delete(listOf(name))
            graph.deleteNode(name)
        } else {
            // A surviving relation still needs the vertex. Remove the deleted
            // entity description and its embedding while keeping the endpoint.
            entitiesVdb.delete(listOf(computeMd5(name)))
            fullEntities.delete(listOf(name))
            graph.upsertNode(
                name,
                mapOf(
                    "entity_id" to name,
                    "entity_type" to "UNKNOWN",
                    "description" to "",
                    "source_id" to "",
                    "purge_placeholder" to "true",
                ),
            )
        }
    }
}

private fun Map<String, Any>?.realSources(): List<String> =
    (this?.get("source_id") as? String)
        .orEmpty()
        .split(Constants.GRAPH_FIELD_SEP)
        .filter { it.isNotEmpty() && it != "manual_creation" && it != "UNKNOWN" }
        .distinct()

private fun refuseUnrecoverableManualContribution(
    record: Map<String, String>?,
    sources: List<String>,
    removedIds: Set<String>,
) {
    if (sources.any { it in removedIds } &&
        "manual_creation" in record?.get("source_id").orEmpty().split(Constants.GRAPH_FIELD_SEP)
    ) {
        throw MissingContributionException("Cannot reconstruct the manual contribution from the document manifest")
    }
}
