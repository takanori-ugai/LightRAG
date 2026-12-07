package lightrag.operate

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.request.ResponseFormat
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.decodeFromJsonElement
import lightrag.core.Constants
import lightrag.core.types.BaseGraphStorage
import lightrag.core.types.BaseKVStorage
import lightrag.core.types.BaseVectorStorage
import lightrag.utils.Prompts
import lightrag.utils.cleanModelJson
import lightrag.utils.computeMd5
import lightrag.utils.repairModelJson
import java.time.Instant

private val logger = KotlinLogging.logger {}

internal fun relationKey(
    source: String,
    target: String,
): String {
    val endpoints = listOf(source, target).sorted()
    if (endpoints.none { '#' in it }) return endpoints.joinToString("#")
    val encoded =
        java.util.Base64
            .getUrlEncoder()
            .withoutPadding()
    return endpoints.joinToString(".") { encoded.encodeToString(it.toByteArray(Charsets.UTF_8)) }
}

/**
 * The result of a chunking operation.
 * @property tokens The number of tokens in the chunk.
 * @property content The content of the chunk.
 * @property chunkOrderIndex The order index of the chunk.
 */
data class ChunkingResult(
    val tokens: Int,
    val content: String,
    val chunkOrderIndex: Int,
)

/**
 * The result of an entity extraction operation.
 * @property entityName The name of the entity.
 * @property entityType The type of the entity.
 * @property description A description of the entity.
 * @property sourceId The ID of the source document.
 */
@Serializable
data class EntityExtractionResult(
    val entityName: String,
    val entityType: String,
    val description: String,
    val sourceId: String,
    val filePath: String = "unknown_source",
    val timestamp: Long = 0,
)

/**
 * The result of a relation extraction operation.
 * @property srcId The ID of the source entity.
 * @property tgtId The ID of the target entity.
 * @property description A description of the relation.
 * @property keywords Keywords associated with the relation.
 * @property weight The weight of the relation.
 * @property sourceId The ID of the source document.
 */
@Serializable
data class RelationExtractionResult(
    val srcId: String,
    val tgtId: String,
    val description: String,
    val keywords: String,
    val weight: Double,
    val sourceId: String,
    val filePath: String = "unknown_source",
    val timestamp: Long = 0,
)

/**
 * Chunks a string by token size.
 * @param tokenizer The tokenizer to use.
 * @param decoder The decoder to use.
 * @param content The content to chunk.
 * @param splitByCharacter The character to split by.
 * @param splitByCharacterOnly Whether to split only by the character.
 * @param chunkOverlapTokenSize The size of the chunk overlap in tokens.
 * @param chunkTokenSize The size of the chunk in tokens.
 * @return A list of [ChunkingResult]s.
 */
fun chunkingByTokenSize(
    // Assuming tokenizer returns list of tokens (Int)
    tokenizer: (String) -> List<Int>,
    decoder: (List<Int>) -> String,
    content: String,
    splitByCharacter: String? = null,
    splitByCharacterOnly: Boolean = false,
    chunkOverlapTokenSize: Int = 100,
    chunkTokenSize: Int = 1200,
): List<ChunkingResult> {
    val tokens = tokenizer(content)
    val results = mutableListOf<ChunkingResult>()

    if (splitByCharacter != null) {
        val rawChunks = content.split(splitByCharacter)
        val processed =
            splitByCharacterChunks(
                rawChunks,
                splitByCharacterOnly,
                chunkTokenSize,
                chunkOverlapTokenSize,
                tokenizer,
                decoder,
                tokens,
            )
        processed.forEachIndexed { index, (len, chunk) -> results.add(ChunkingResult(len, chunk.trim(), index)) }
    } else {
        results.addAll(sequentialChunks(tokens, chunkTokenSize, chunkOverlapTokenSize, decoder))
    }
    return results
}

private fun splitByCharacterChunks(
    rawChunks: List<String>,
    splitByCharacterOnly: Boolean,
    chunkTokenSize: Int,
    chunkOverlapTokenSize: Int,
    tokenizer: (String) -> List<Int>,
    decoder: (List<Int>) -> String,
    fullTokens: List<Int>,
): List<Pair<Int, String>> {
    val newChunks = mutableListOf<Pair<Int, String>>()
    if (splitByCharacterOnly) {
        rawChunks.forEach { chunk ->
            val chunkTokens = tokenizer(chunk)
            if (chunkTokens.size > chunkTokenSize) {
                logger.warn {
                    "Chunk split_by_character exceeds token limit: len=${chunkTokens.size} limit=$chunkTokenSize"
                }
                throw IllegalArgumentException("Chunk token limit exceeded: ${chunkTokens.size} > $chunkTokenSize")
            }
            newChunks.add(chunkTokens.size to chunk)
        }
    } else {
        rawChunks.forEach { chunk ->
            val chunkTokens = tokenizer(chunk)
            if (chunkTokens.size > chunkTokenSize) {
                var start = 0
                while (start < chunkTokens.size) {
                    val end = minOf(start + chunkTokenSize, fullTokens.size)
                    val chunkContent = decoder(fullTokens.subList(start, end))
                    newChunks.add(minOf(chunkTokenSize, fullTokens.size - start) to chunkContent)
                    start += (chunkTokenSize - chunkOverlapTokenSize)
                }
            } else {
                newChunks.add(chunkTokens.size to chunk)
            }
        }
    }
    return newChunks
}

private fun sequentialChunks(
    tokens: List<Int>,
    chunkTokenSize: Int,
    chunkOverlapTokenSize: Int,
    decoder: (List<Int>) -> String,
): List<ChunkingResult> {
    val results = mutableListOf<ChunkingResult>()
    var start = 0
    var index = 0
    while (start < tokens.size) {
        val end = minOf(start + chunkTokenSize, tokens.size)
        val chunkTokens = tokens.subList(start, end)
        val chunkContent = decoder(chunkTokens)
        results.add(ChunkingResult(chunkTokens.size, chunkContent.trim(), index))
        start += (chunkTokenSize - chunkOverlapTokenSize)
        index++
    }
    return results
}

/**
 * Extracts entities and relationships from a map of chunks.
 * @param chunks A map of chunks.
 * @param globalConfig The global configuration.
 * @return A pair of maps containing the extracted entities and relationships.
 */
suspend fun extractEntities(
    chunks: Map<String, Map<String, Any>>,
    globalConfig: Map<String, Any?>,
    tokenizer: ((String) -> List<Int>)? = null,
): Pair<Map<String, List<EntityExtractionResult>>, Map<String, List<RelationExtractionResult>>> {
    val model = requireNotNull(globalConfig["llm_model_func"] as? ChatModel) { "No ChatModel provided for entity extraction" }
    val nodes = mutableMapOf<String, MutableList<EntityExtractionResult>>()
    val edges = mutableMapOf<String, MutableList<RelationExtractionResult>>()
    val entityTypes =
        (globalConfig["entity_types"] as? List<*>)?.joinToString(", ")
            ?: "Person, Organization, Location, Event, Concept"
    val language = globalConfig["language"] as? String ?: "English"
    val gleaning = (globalConfig["entity_extract_max_gleaning"] as? Number)?.toInt() ?: 1
    val tokenLimit = (globalConfig["max_extract_input_tokens"] as? Number)?.toInt() ?: 20480
    val systemPrompt =
        Prompts.ENTITY_EXTRACTION_SYSTEM_PROMPT
            .replace("{{entity_types}}", entityTypes)
            .replace("{{language}}", language)

    for ((chunkKey, chunkData) in chunks) {
        val content = chunkData["content"] as? String ?: continue
        val filePath = chunkData["file_path"] as? String ?: "unknown_source"
        val timestamp = Instant.now().epochSecond
        val userPrompt =
            Prompts.ENTITY_EXTRACTION_USER_PROMPT
                .replace("{{entity_types}}", entityTypes)
                .replace("{{input_text}}", content)
        val initialMessages = listOf(SystemMessage(systemPrompt), UserMessage(userPrompt))
        val initialRequest =
            ChatRequest
                .builder()
                .messages(initialMessages)
                .responseFormat(ResponseFormat.JSON)
                .build()
        val initialResponse =
            model
                .chat(initialRequest)
                .aiMessage()
                ?.text()
                .orEmpty()
        val initial =
            decodeExtraction(initialResponse)
                ?: throw IllegalStateException("Invalid extraction JSON for chunk $chunkKey")
        val (initialNodes, initialEdges) = processExtractionResult(initial, chunkKey, filePath, timestamp, directedRelations = true)
        val chunkNodes = initialNodes.toMutableMap()
        val chunkEdges = initialEdges.toMutableMap()
        if (gleaning > 0) {
            val followUp =
                "Extract only missing or corrected entities and relationships from the original text. " +
                    "Return the same JSON object with entities and relations arrays, or empty arrays if there are no corrections."
            val inputTokens =
                tokenizer?.let { count ->
                    listOf(systemPrompt, userPrompt, initialResponse, followUp).sumOf { count(it).size }
                }
            if (tokenLimit <= 0 || inputTokens == null || inputTokens <= tokenLimit) {
                val messages = initialMessages + listOf(AiMessage(initialResponse), UserMessage(followUp))
                val request =
                    ChatRequest
                        .builder()
                        .messages(messages)
                        .responseFormat(ResponseFormat.JSON)
                        .build()
                val response =
                    try {
                        model
                            .chat(request)
                            .aiMessage()
                            ?.text()
                            .orEmpty()
                    } catch (e: kotlinx.coroutines.CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        logger.warn(e) { "Follow-up extraction failed for chunk $chunkKey; retaining the initial extraction" }
                        ""
                    }
                val gleaned =
                    decodeExtraction(response) ?: run {
                        logger.warn { "Invalid follow-up extraction JSON for chunk $chunkKey; retaining the initial extraction" }
                        ExtractionResult()
                    }
                val (extraNodes, extraEdges) =
                    processExtractionResult(
                        gleaned,
                        chunkKey,
                        filePath,
                        Instant.now().epochSecond,
                        directedRelations = true,
                    )
                preferDetailed(chunkNodes, extraNodes) { it.description }
                preferDetailed(chunkEdges, extraEdges) { it.description }
            }
        }
        chunkNodes.forEach { (name, list) -> nodes.computeIfAbsent(name) { mutableListOf() }.addAll(list) }
        chunkEdges.values.forEach { list ->
            val first = list.first()
            edges.computeIfAbsent(relationKey(first.srcId, first.tgtId)) { mutableListOf() }.addAll(list)
        }
    }

    return nodes to edges
}

/**
 * Processes the result of an extraction operation.
 * @param result The extraction result.
 * @param chunkKey The key of the chunk.
 * @return A pair of maps containing the processed entities and relationships.
 */
fun processExtractionResult(
    result: ExtractionResult,
    chunkKey: String,
    filePath: String = "unknown_source",
    timestamp: Long = 0,
    directedRelations: Boolean = false,
): Pair<Map<String, List<EntityExtractionResult>>, Map<String, List<RelationExtractionResult>>> {
    val nodes = mutableMapOf<String, List<EntityExtractionResult>>()
    val edges = mutableMapOf<String, List<RelationExtractionResult>>()

    for (entity in result.entities) {
        val name = normalizeExtractedText(entity.name, identifier = true)
        val type = normalizeExtractedType(entity.type) ?: continue
        val description = normalizeExtractedText(entity.description)
        if (name.isEmpty() || description.isEmpty()) continue
        val item = EntityExtractionResult(name, type, description, chunkKey, filePath, timestamp)
        nodes[name] = nodes[name].orEmpty() + item
    }

    for (relation in result.relations) {
        val source = normalizeExtractedText(relation.source, identifier = true)
        val target = normalizeExtractedText(relation.target, identifier = true)
        val description = normalizeExtractedText(relation.description)
        if (source.isEmpty() || target.isEmpty() || source == target || description.isEmpty()) continue
        val key = if (directedRelations) Json.encodeToString(listOf(source, target)) else relationKey(source, target)
        val item =
            RelationExtractionResult(
                source,
                target,
                description,
                normalizeExtractedText(relation.keywords, identifier = true),
                1.0,
                chunkKey,
                filePath,
                timestamp,
            )
        edges[key] = edges[key].orEmpty() + item
    }

    return nodes to edges
}

private val extractionJson = Json { ignoreUnknownKeys = true }

private fun decodeExtraction(response: String): ExtractionResult? {
    val payload = cleanModelJson(response)
    if (payload.isEmpty()) return null
    return try {
        extractionJson.decodeFromString<ExtractionResult>(payload)
    } catch (_: SerializationException) {
        val repaired = repairModelJson(payload) ?: return null
        try {
            extractionJson.decodeFromJsonElement<ExtractionResult>(repaired)
        } catch (_: SerializationException) {
            null
        }
    }
}

private fun <T> preferDetailed(
    base: MutableMap<String, List<T>>,
    additions: Map<String, List<T>>,
    description: (T) -> String,
) {
    for ((key, candidates) in additions) {
        val oldLength = base[key]?.firstOrNull()?.let { codePointLength(description(it)) } ?: -1
        if (codePointLength(description(candidates.first())) > oldLength) base[key] = candidates
    }
}

private fun codePointLength(text: String): Int = text.codePointCount(0, text.length)

/**
 * Merges explicit entities before relations. Callers must persist the document's
 * candidate anchors before calling this function and serialize graph writers.
 */
suspend fun mergeNodesAndEdges(
    nodes: Map<String, List<EntityExtractionResult>>,
    edges: Map<String, List<RelationExtractionResult>>,
    knowledgeGraphInst: BaseGraphStorage,
    entitiesVdb: BaseVectorStorage,
    relationshipsVdb: BaseVectorStorage,
    mergeExisting: Boolean = true,
    describe: suspend (String, String, List<String>) -> String = { _, _, fragments -> fragments.joinToString(Constants.GRAPH_FIELD_SEP) },
    embeddingContent: (String) -> String = { it },
    sourceLimits: GraphSourceLimits = GraphSourceLimits(),
    entityChunks: BaseKVStorage? = null,
    relationChunks: BaseKVStorage? = null,
    rebuiltEntitySources: Map<String, List<String>> = emptyMap(),
    rebuiltRelationSources: Map<String, List<String>> = emptyMap(),
) {
    val stagedNodes = mutableMapOf<String, Map<String, String>>()
    val stagedWrites = mutableListOf<suspend () -> Unit>()
    val nodeTracking = mutableMapOf<String, List<String>>()
    val edgeTracking = mutableMapOf<String, List<String>>()

    fun accepts(
        source: String,
        visible: List<String>,
        full: List<String>,
    ): Boolean = if (mergeExisting) sourceLimits.accepts(source, visible) else source in visible.ifEmpty { full.take(1) }

    fun stageNode(
        name: String,
        data: Map<String, String>,
    ) {
        val content = embeddingContent("$name\n${data["description"].orEmpty()}")
        stagedNodes[name] = data
        stagedWrites.add {
            knowledgeGraphInst.upsertNode(name, data)
            entitiesVdb.upsert(
                mapOf(
                    entityVectorId(name) to
                        mapOf(
                            "content" to content,
                            "entity_name" to name,
                            "entity_type" to (data["entity_type"] ?: "UNKNOWN"),
                            "created_at" to (data["created_at"]?.toLongOrNull() ?: 0L),
                            "source_id" to data["source_id"].orEmpty(),
                            "file_path" to (data["file_path"] ?: "unknown_source"),
                        ),
                ),
            )
            entitiesVdb.delete(listOf(computeMd5(name)))
        }
    }

    for ((name, candidates) in nodes) {
        val existing = if (mergeExisting) knowledgeGraphInst.getNode(name).orEmpty() else emptyMap()
        val previous = if (mergeExisting) entityChunks.trackedSourcesForRecord(name, existing) else emptyList()
        val full = rebuiltEntitySources[name] ?: (previous + candidates.map { it.sourceId }).filter(::isEvidence).distinct()
        val visible = sourceLimits.visible(full, relation = false)
        val descriptionSources = if (mergeExisting) full else listOf(candidates.first().sourceId)
        val accepted = candidates.filter { accepts(it.sourceId, visible, descriptionSources) }
        nodeTracking[name] = full
        if (existing.isNotEmpty() && accepted.isEmpty()) continue

        val newDescriptions =
            accepted
                .distinctBy { it.description }
                .sortedWith(compareBy<EntityExtractionResult> { it.timestamp }.thenByDescending { codePointLength(it.description) })
                .map { it.description }
        val fragments = descriptionFragments(existing, newDescriptions).ifEmpty { listOf("Entity $name") }
        val description = mergedDescription(existing, "Entity", name, fragments, describe)
        val types = accepted.map { it.entityType } + listOfNotNull(existing["entity_type"]?.substringBefore(',')?.trim())
        val majorityType =
            types
                .groupingBy { it }
                .eachCount()
                .maxByOrNull { it.value }
                ?.key ?: "UNKNOWN"
        val data =
            existing +
                mapOf(
                    "entity_id" to name,
                    "entity_type" to majorityType,
                    "purge_placeholder" to "false",
                    "manual_contribution" to existing.hasManualContribution().toString(),
                    "truncate" to sourceLimits.truncation(full, visible),
                    "description" to description,
                    "source_id" to visible.joinToString(Constants.GRAPH_FIELD_SEP),
                    "file_path" to sourceLimits.paths(existing["file_path"].graphSources() + accepted.map { it.filePath }),
                    "created_at" to Instant.now().epochSecond.toString(),
                ) + fragmentMetadata(description, fragments)
        stageNode(name, data)
    }

    for ((key, candidates) in edges) {
        val first = candidates.first()
        val (src, tgt) = listOf(first.srcId, first.tgtId).sorted()
        val existing = if (mergeExisting) knowledgeGraphInst.getEdge(src, tgt).orEmpty() else emptyMap()
        // Legacy rows can establish applied evidence only from their visible projection.
        val appliedBefore = existing["applied_source_ids"] ?: existing["source_id"]
        val previous = if (mergeExisting) relationChunks.trackedSourcesForRecord(key, existing, appliedBefore) else emptyList()
        val full = rebuiltRelationSources[key] ?: (previous + candidates.map { it.sourceId }).filter(::isEvidence).distinct()
        val visible = sourceLimits.visible(full, relation = true)
        val accepted =
            candidates.filter {
                accepts(it.sourceId, visible, full)
            }
        edgeTracking[key] = full
        if (existing.isNotEmpty() && accepted.isEmpty()) continue

        val newDescriptions =
            accepted
                .distinctBy { it.description }
                .sortedWith(compareBy<RelationExtractionResult> { it.timestamp }.thenByDescending { codePointLength(it.description) })
                .map { it.description }
        val fragments = descriptionFragments(existing, newDescriptions).ifEmpty { listOf("Relation between $src and $tgt") }
        val relationName = if (mergeExisting) "($src, $tgt)" else "$src-$tgt"
        val description = mergedDescription(existing, "Relation", relationName, fragments, describe)
        val keywords =
            (existing["keywords"].graphSources() + accepted.map { it.keywords })
                .flatMap { it.split(",") }
                .map(String::trim)
                .filter(String::isNotEmpty)
                .toSortedSet()
                .joinToString(",")
        val oldSources = appliedBefore.realGraphSources().toSet()
        val applied = (oldSources + accepted.map { it.sourceId }.filter(::isEvidence)).joinToString(Constants.GRAPH_FIELD_SEP)
        val addedWeight = accepted.filter { isEvidence(it.sourceId) && it.sourceId !in oldSources }.sumOf { it.weight }
        val oldWeight = if (existing.isEmpty()) 0.0 else existing["weight"]?.toDoubleOrNull()?.takeIf(Double::isFinite) ?: 1.0
        val weight = maxOf(oldWeight + addedWeight, visible.size.toDouble())
        val filePath = sourceLimits.paths(existing["file_path"].graphSources() + accepted.map { it.filePath })
        val sourceId = visible.joinToString(Constants.GRAPH_FIELD_SEP)
        val now = Instant.now().epochSecond.toString()
        val edgeData =
            existing +
                mapOf(
                    "weight" to weight.toString(),
                    "applied_source_ids" to applied,
                    "manual_contribution" to existing.hasManualContribution().toString(),
                    "truncate" to sourceLimits.truncation(full, visible),
                    "description" to description,
                    "keywords" to keywords,
                    "source_id" to sourceId,
                    "src_id" to src,
                    "tgt_id" to tgt,
                    "file_path" to filePath,
                    "created_at" to now,
                ) + fragmentMetadata(description, fragments)
        val relContent = embeddingContent("$keywords\t$src\n$tgt\n$description")

        for (name in listOf(src, tgt)) {
            val node = stagedNodes[name] ?: knowledgeGraphInst.getNode(name)
            if (node == null) {
                nodeTracking[name] = full
                stageNode(
                    name,
                    mapOf(
                        "entity_id" to name,
                        "entity_type" to "UNKNOWN",
                        "description" to description,
                        "source_id" to sourceLimits.visible(full, relation = false).joinToString(Constants.GRAPH_FIELD_SEP),
                        "file_path" to filePath,
                        "created_at" to now,
                        "truncate" to sourceLimits.truncation(full, sourceLimits.visible(full, relation = false)),
                    ),
                )
            } else if (mergeExisting) {
                val previousNodeSources = nodeTracking[name] ?: entityChunks.trackedSourcesForRecord(name, node)
                val combined = (previousNodeSources + full).distinct()
                if (combined != previousNodeSources) nodeTracking[name] = combined
                val nodeSourceId = sourceLimits.visible(combined, relation = false).joinToString(Constants.GRAPH_FIELD_SEP)
                if (nodeSourceId != node["source_id"] ||
                    (name !in stagedNodes && entitiesVdb.getById(entityVectorId(name))?.get("source_id") != nodeSourceId)
                ) {
                    stageNode(name, node + ("source_id" to nodeSourceId))
                }
            }
        }

        stagedWrites.add {
            val vectorId = relationshipsVdb.relationVectorId(src, tgt)
            knowledgeGraphInst.upsertEdge(src, tgt, edgeData)
            relationshipsVdb.upsert(
                mapOf(
                    vectorId to
                        mapOf(
                            "content" to relContent,
                            "src_id" to src,
                            "tgt_id" to tgt,
                            "keywords" to keywords,
                            "description" to description,
                            "weight" to weight,
                            "created_at" to now.toLong(),
                            "source_id" to sourceId,
                            "file_path" to filePath,
                        ),
                ),
            )
            relationshipsVdb.deleteRelationVectors(src, tgt, keep = vectorId)
        }
    }

    entityChunks.writeSources(nodeTracking)
    relationChunks.writeSources(edgeTracking)
    stagedWrites.forEach { it() }
}

private const val DESCRIPTION_FRAGMENTS = "description_fragments"
private const val DESCRIPTION_DIGEST = "description_digest"

private fun previousFragments(existing: Map<String, String>): List<String> {
    val description = existing["description"].orEmpty()
    val fragments = existing[DESCRIPTION_FRAGMENTS]
    return if (fragments != null && existing[DESCRIPTION_DIGEST] == computeMd5(description)) {
        Json.decodeFromString<List<String>>(fragments)
    } else {
        description.split(Constants.GRAPH_FIELD_SEP).filter { it.isNotBlank() }
    }
}

private fun descriptionFragments(
    existing: Map<String, String>,
    incoming: List<String>,
): List<String> = (previousFragments(existing) + incoming).filter { it.isNotBlank() }.distinct()

private suspend fun mergedDescription(
    existing: Map<String, String>,
    type: String,
    name: String,
    fragments: List<String>,
    describe: suspend (String, String, List<String>) -> String,
): String {
    val previous = previousFragments(existing)
    if (existing[DESCRIPTION_FRAGMENTS] != null && fragments == previous) return existing["description"].orEmpty()

    val storedDescriptions = existing["description"].graphSources()
    val additions = fragments - previous.toSet()
    val inputs = (storedDescriptions + additions).distinct().ifEmpty { fragments }
    return describe(type, name, inputs)
}

private fun fragmentMetadata(
    description: String,
    fragments: List<String>,
): Map<String, String> = mapOf(DESCRIPTION_FRAGMENTS to Json.encodeToString(fragments), DESCRIPTION_DIGEST to computeMd5(description))
