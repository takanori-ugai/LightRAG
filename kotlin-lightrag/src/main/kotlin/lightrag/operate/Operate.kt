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

internal suspend fun deleteLegacyRelationIndex(
    source: String,
    target: String,
    vectors: BaseVectorStorage,
    relations: BaseKVStorage?,
) {
    val endpoints = listOf(source, target).sorted()
    val oldKey = endpoints.joinToString("#")
    if (oldKey == relationKey(source, target)) return

    fun belongsToEdge(row: Map<String, Any>?): Boolean =
        listOfNotNull(row?.get("src_id") as? String, row?.get("tgt_id") as? String).sorted() == endpoints

    val oldId = computeMd5(oldKey)
    if (belongsToEdge(vectors.getById(oldId))) vectors.delete(listOf(oldId))
    if (relations != null && belongsToEdge(relations.getById(oldKey))) relations.delete(listOf(oldKey))
}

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
        val initial =
            decodeExtraction(
                model
                    .chat(initialRequest)
                    .aiMessage()
                    ?.text()
                    .orEmpty(),
            )
                ?: throw IllegalStateException("Invalid extraction JSON for chunk $chunkKey")
        val (initialNodes, initialEdges) = processExtractionResult(initial, chunkKey, filePath, timestamp, includeEndpoints = false)
        val chunkNodes = initialNodes.toMutableMap()
        val chunkEdges = initialEdges.toMutableMap()
        if (gleaning > 0) {
            val prior = Json.encodeToString(initial)
            val followUp =
                "Extract only missing or corrected entities and relationships from the original text. " +
                    "Return the same JSON object with entities and relations arrays, or empty arrays if there are no corrections."
            val inputTokens =
                tokenizer?.let { count ->
                    listOf(systemPrompt, userPrompt, prior, followUp).sumOf { count(it).size }
                }
            if (tokenLimit <= 0 || inputTokens == null || inputTokens <= tokenLimit) {
                val messages = initialMessages + listOf(AiMessage(prior), UserMessage(followUp))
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
                val (extraNodes, extraEdges) = processExtractionResult(gleaned, chunkKey, filePath, timestamp, includeEndpoints = false)
                preferDetailed(chunkNodes, extraNodes) { it.description }
                preferDetailed(chunkEdges, extraEdges) { it.description }
            }
        }
        addMissingEndpoints(chunkNodes, chunkEdges)
        chunkNodes.forEach { (name, list) -> nodes.computeIfAbsent(name) { mutableListOf() }.addAll(list) }
        chunkEdges.forEach { (key, list) -> edges.computeIfAbsent(key) { mutableListOf() }.addAll(list) }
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
    includeEndpoints: Boolean = true,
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
        val key = relationKey(source, target)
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

    if (includeEndpoints) addMissingEndpoints(nodes, edges)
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
        val oldLength = base[key]?.maxOfOrNull { description(it).length } ?: -1
        val newLength = candidates.maxOfOrNull { description(it).length } ?: -1
        if (newLength > oldLength) base[key] = candidates
    }
}

private fun addMissingEndpoints(
    nodes: MutableMap<String, List<EntityExtractionResult>>,
    edges: Map<String, List<RelationExtractionResult>>,
) {
    for (edge in edges.values.flatten()) {
        for (name in listOf(edge.srcId, edge.tgtId)) {
            nodes.putIfAbsent(
                name,
                listOf(
                    EntityExtractionResult(
                        name,
                        "UNKNOWN",
                        edge.description,
                        edge.sourceId,
                        edge.filePath,
                        edge.timestamp,
                    ),
                ),
            )
        }
    }
}

/**
 * Merges nodes and edges into the knowledge graph.
 * @param nodes A map of nodes.
 * @param edges A map of edges.
 * @param knowledgeGraphInst The knowledge graph instance.
 * @param entitiesVdb The vector storage for entities.
 * @param relationshipsVdb The vector storage for relationships.
 * @param fullEntities The key-value storage for full entities.
 * @param fullRelations The key-value storage for full relations.
 */
suspend fun mergeNodesAndEdges(
    nodes: Map<String, List<EntityExtractionResult>>,
    edges: Map<String, List<RelationExtractionResult>>,
    knowledgeGraphInst: BaseGraphStorage,
    entitiesVdb: BaseVectorStorage,
    relationshipsVdb: BaseVectorStorage,
    fullEntities: BaseKVStorage? = null,
    fullRelations: BaseKVStorage? = null,
    mergeExisting: Boolean = true,
    describe: suspend (String, String, List<String>) -> String = { _, _, fragments -> fragments.joinToString(Constants.GRAPH_FIELD_SEP) },
    embeddingContent: (String) -> String = { it },
) {
    // 1. Process Nodes
    for ((name, entityList) in nodes) {
        val existing = if (mergeExisting) knowledgeGraphInst.getNode(name).orEmpty() else emptyMap()
        val newDescriptions =
            entityList
                .sortedWith(compareBy<EntityExtractionResult> { it.timestamp }.thenByDescending { it.description.length })
                .map { it.description }
        val fragments = descriptionFragments(existing, newDescriptions)
        val description = mergedDescription(existing, "Entity", name, fragments, describe)
        val sourceIds = mergeGraphFields(existing["source_id"], entityList.map { it.sourceId })
        val filePath = mergeGraphFields(existing["file_path"], entityList.map { it.filePath })
        val typeCounts =
            (
                entityList
                    .filterNot { it.sourceId in existing["source_id"].orEmpty().split(Constants.GRAPH_FIELD_SEP) }
                    .map { it.entityType } + listOfNotNull(existing["entity_type"])
            ).mapNotNull(::normalizeExtractedType)
                .filter { it != "unknown" }
                .groupingBy { it }
                .eachCount()
        val majorityType =
            typeCounts.entries.minWithOrNull(compareByDescending<Map.Entry<String, Int>> { it.value }.thenBy { it.key })?.key ?: "UNKNOWN"

        val nodeData =
            existing +
                mapOf(
                    "entity_id" to name,
                    "entity_type" to majorityType,
                    "purge_placeholder" to "false",
                    "description" to description,
                    "source_id" to sourceIds,
                    "file_path" to filePath,
                    "created_at" to Instant.now().epochSecond.toString(),
                ) + fragmentMetadata(description, fragments)

        val entityContent = embeddingContent("$name\n$description")
        val vdbData =
            mapOf(
                computeMd5(name) to
                    mapOf(
                        "content" to entityContent,
                        "entity_name" to name,
                        "entity_type" to majorityType,
                        "created_at" to nodeData.getValue("created_at").toLong(),
                        "source_id" to sourceIds,
                        "file_path" to filePath,
                    ),
            )
        knowledgeGraphInst.upsertNode(name, nodeData)
        fullEntities?.upsert(mapOf(name to nodeData))
        entitiesVdb.upsert(vdbData)
    }

    // 2. Process Edges
    for ((key, edgeList) in edges) {
        val first = edgeList.first()
        val (src, tgt) = listOf(first.srcId, first.tgtId).sorted()
        val existing = if (mergeExisting) knowledgeGraphInst.getEdge(src, tgt).orEmpty() else emptyMap()
        val newDescriptions =
            edgeList
                .sortedWith(compareBy<RelationExtractionResult> { it.timestamp }.thenByDescending { it.description.length })
                .map { it.description }
        val fragments = descriptionFragments(existing, newDescriptions)
        val description = mergedDescription(existing, "Relation", "$src ↔ $tgt", fragments, describe)
        val allKeywords =
            (listOfNotNull(existing["keywords"]) + edgeList.map { it.keywords })
                .flatMap { it.split(",") }
                .map { it.trim() }
                .filter { it.isNotEmpty() }
                .toSortedSet()
                .joinToString(",")
        val sourceIds = mergeGraphFields(existing["source_id"], edgeList.map { it.sourceId })
        val oldSources = existing["source_id"].orEmpty().split(Constants.GRAPH_FIELD_SEP).toSet()
        val evidenceCount = sourceIds.split(Constants.GRAPH_FIELD_SEP).count(::isEvidence)
        val addedWeight = edgeList.filter { isEvidence(it.sourceId) && it.sourceId !in oldSources }.sumOf { it.weight }
        val oldWeight = existing["weight"]?.toDoubleOrNull()?.takeIf { it.isFinite() && it >= 0 } ?: 0.0
        val weight = maxOf(oldWeight + addedWeight, evidenceCount.toDouble())
        val filePath = mergeGraphFields(existing["file_path"], edgeList.map { it.filePath })

        val edgeData =
            existing +
                mapOf(
                    "weight" to weight.toString(),
                    "description" to description,
                    "keywords" to allKeywords,
                    "source_id" to sourceIds,
                    "src_id" to src,
                    "tgt_id" to tgt,
                    "file_path" to filePath,
                    "created_at" to Instant.now().epochSecond.toString(),
                ) + fragmentMetadata(description, fragments)

        val relContent = embeddingContent("$allKeywords\t$src\n$tgt\n$description")
        val vdbData =
            mapOf(
                computeMd5(key) to
                    mapOf(
                        "content" to relContent,
                        "src_id" to src,
                        "tgt_id" to tgt,
                        "keywords" to allKeywords,
                        "created_at" to edgeData.getValue("created_at").toLong(),
                        "source_id" to sourceIds,
                        "file_path" to filePath,
                    ),
            )
        knowledgeGraphInst.upsertEdge(src, tgt, edgeData)
        fullRelations?.upsert(mapOf(key to edgeData))
        relationshipsVdb.upsert(vdbData)
        deleteLegacyRelationIndex(src, tgt, relationshipsVdb, fullRelations)
    }
}

private fun mergeGraphFields(
    existing: String?,
    additions: List<String>,
): String =
    (listOfNotNull(existing) + additions)
        .flatMap { it.split(Constants.GRAPH_FIELD_SEP) }
        .filter { it.isNotBlank() }
        .distinct()
        .joinToString(Constants.GRAPH_FIELD_SEP)

private fun isEvidence(source: String): Boolean = source.isNotBlank() && source != "manual_creation" && source != "UNKNOWN"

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
): String =
    if (existing[DESCRIPTION_FRAGMENTS] != null && fragments == previousFragments(existing)) {
        existing["description"].orEmpty()
    } else {
        describe(type, name, fragments)
    }

private fun fragmentMetadata(
    description: String,
    fragments: List<String>,
): Map<String, String> = mapOf(DESCRIPTION_FRAGMENTS to Json.encodeToString(fragments), DESCRIPTION_DIGEST to computeMd5(description))
