package lightrag.operate

import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.StreamingChatModel
import dev.langchain4j.model.output.FinishReason
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import lightrag.core.CacheData
import lightrag.core.QueryParam
import lightrag.core.QueryParamCache
import lightrag.core.QueryResult
import lightrag.core.types.BaseKVStorage
import lightrag.core.types.BaseVectorStorage
import lightrag.utils.Prompts
import lightrag.utils.computeMd5

private val logger = KotlinLogging.logger {}

/**
 * Represents the context of a chunk.
 * @property referenceId The reference ID of the chunk.
 * @property content The content of the chunk.
 */
@Serializable
data class ChunkContext(
    @SerialName("reference_id")
    val referenceId: String?,
    val content: String?,
    @SerialName("content_headings") val contentHeadings: String? = null,
)

/**
 * The default maximum number of total tokens.
 */
const val DEFAULT_MAX_TOTAL_TOKENS = 30000 // From python/constants.py

/**
 * Parameters for a naive query.
 * @property query The query string.
 * @property chunksVdb The vector storage for chunks.
 * @property queryParam The query parameters.
 * @property globalConfig The global configuration.
 * @property hashingKv The key-value storage for hashing.
 * @property systemPrompt The system prompt.
 * @property chatModel The chat model to use.
 * @property tokenizer The tokenizer to use.
 * @property decoder The decoder to use.
 */
data class NaiveQueryParams(
    val query: String,
    val chunksVdb: BaseVectorStorage,
    val queryParam: QueryParam,
    val globalConfig: Map<String, Any?>,
    val hashingKv: BaseKVStorage? = null,
    val systemPrompt: String? = null,
    val chatModel: ChatModel? = null,
    val tokenizer: ((String) -> List<Int>),
    val decoder: ((List<Int>) -> String),
    val textChunksDb: BaseKVStorage? = null,
    val streamingChatModel: StreamingChatModel? = null,
)

// Equivalent to python's _get_vector_context
private suspend fun getVectorContext(
    query: String,
    chunksVdb: BaseVectorStorage,
    queryParam: QueryParam,
    // Not used in naive, so omitting for now
): List<Map<String, Any?>> {
    try {
        val searchTopK = queryParam.effectiveChunkTopK()
        val cosineThreshold = chunksVdb.cosineBetterThanThreshold // Assuming this exists

        val results = chunksVdb.query(query, searchTopK)
        if (results.isEmpty()) {
            logger.info { "Naive query: 0 chunks (chunk_top_k:$searchTopK cosine:$cosineThreshold)" }
            return emptyList()
        }

        val validChunks = mutableListOf<Map<String, Any?>>()
        for (result in results) {
            if (result["content"] is String) {
                val chunkWithMetadata =
                    mapOf(
                        "content" to result["content"],
                        "created_at" to result["created_at"],
                        "file_path" to (result["file_path"] ?: "unknown_source"),
                        // Mark the source type so consumers know this came from the vector store
                        "source_type" to "vector",
                        "chunk_id" to (result["chunk_id"] ?: result["id"]),
                        "content_headings" to result["content_headings"],
                    )
                validChunks.add(chunkWithMetadata)
            }
        }

        logger.info { "Naive query: ${validChunks.size} chunks (chunk_top_k:$searchTopK cosine:$cosineThreshold)" }
        return validChunks
    } catch (e: IllegalStateException) {
        logger.error(e) { "Illegal state in _getVectorContext" }
        return emptyList()
    } catch (e: IllegalArgumentException) {
        logger.error(e) { "Invalid input in _getVectorContext" }
        return emptyList()
    }
}

// Equivalent to python's generate_reference_list_from_chunks

/**
 * This function assumes chunk_id and file_path are present in the chunk map.
 * It adds "reference_id" to each processed chunk.
 * @param chunks The chunks to process.
 * @return A pair of the list of references and the list of processed chunks.
 */
fun generateReferenceListFromChunks(chunks: List<Map<String, Any?>>): Pair<List<Map<String, String>>, List<Map<String, Any?>>> {
    val paths = chunks.map { it["file_path"] as? String }
    val counts =
        paths
            .filterNotNull()
            .filter { it.isNotEmpty() && it != "unknown_source" }
            .groupingBy { it }
            .eachCount()
    val referenceIds =
        counts.keys
            .sortedByDescending { counts.getValue(it) }
            .mapIndexed { index, path -> path to (index + 1).toString() }
            .toMap()
    val references = referenceIds.map { (path, id) -> mapOf("file_path" to path, "reference_id" to id) }
    val processed =
        chunks.zip(paths) { chunk, path ->
            chunk + ("reference_id" to referenceIds[path].orEmpty())
        }
    return references to processed
}

internal fun QueryParam.effectiveChunkTopK(): Int = if (chunkTopK == 0) topK else chunkTopK

internal fun renderChunksContext(chunks: List<Map<String, Any?>>): String =
    chunks.joinToString("\n") {
        Json.encodeToString(
            ChunkContext(
                it["reference_id"] as? String ?: "",
                it["content"] as? String ?: "",
                (it["content_headings"] as? String)?.takeIf(String::isNotBlank),
            ),
        )
    }

/** Keeps the longest ranked prefix of complete chunks that fits the rendered row budget. */
@Suppress("UNUSED_PARAMETER")
fun processChunksUnified(
    query: String,
    uniqueChunks: List<Map<String, Any?>>,
    queryParam: QueryParam,
    globalConfig: Map<String, Any?>,
    sourceType: String,
    chunkTokenLimit: Int,
    tokenizer: ((String) -> List<Int>),
    decoder: ((List<Int>) -> String),
): List<Map<String, Any?>> {
    if (chunkTokenLimit <= 0) return emptyList()
    for (size in uniqueChunks.size downTo 1) {
        val prefix = uniqueChunks.subList(0, size)
        val (_, annotated) = generateReferenceListFromChunks(prefix)
        if (tokenizer(renderChunksContext(annotated)).size <= chunkTokenLimit) return prefix
    }
    return emptyList()
}

/**
 * Truncates a text to a maximum number of tokens.
 * @param text The text to truncate.
 * @param maxTokenSize The maximum number of tokens.
 * @param tokenizer The tokenizer to use.
 * @param decoder The decoder to use.
 * @return The truncated text.
 */
fun truncateTextByTokenSize(
    text: String,
    maxTokenSize: Int,
    tokenizer: ((String) -> List<Int>),
    decoder: ((List<Int>) -> String),
): String {
    val tokens = tokenizer(text)
    if (tokens.size <= maxTokenSize) {
        return text
    }
    return decoder(tokens.subList(0, maxTokenSize))
}

/**
 * Converts entities, relations, chunks, and references to a JSON format.
 * @param entities The list of entities.
 * @param relations The list of relations.
 * @param chunks The list of chunks.
 * @param references The list of references.
 * @param queryMode The query mode.
 * @param metadata Additional query metadata.
 * @return A map representing the JSON format.
 */
fun convertToJsonFormat(
    entities: List<Map<String, Any?>>,
    relations: List<Map<String, Any?>>,
    chunks: List<Map<String, Any?>>,
    references: List<Map<String, String>>,
    queryMode: String,
    metadata: Map<String, Any?> = emptyMap(),
): Map<String, Any?> {
    val dataMap =
        mutableMapOf<String, Any?>(
            "entities" to entities,
            "relationships" to relations,
            "chunks" to chunks,
            "references" to references,
        )
    return mapOf(
        "status" to "success",
        "message" to "Query processed successfully",
        "data" to dataMap,
        "metadata" to (mapOf("query_mode" to queryMode) + metadata),
    )
}

// Cache helpers moved to QueryProcessor
// For now, just re-implementing saveQueryCache here.
private suspend fun saveQueryCache(
    params: NaiveQueryParams,
    argsHash: String,
    content: String,
    userQuery: String,
    maxTotalTokens: Int,
) {
    if (params.queryParam.conversationHistory.isNotEmpty()) return
    if (params.hashingKv != null && (params.globalConfig["enable_llm_cache"] as? Boolean == true)) {
        val queryParamDict =
            QueryParamCache(
                mode = params.queryParam.mode,
                responseType = params.queryParam.responseType,
                topK = params.queryParam.topK,
                chunkTopK = params.queryParam.chunkTopK,
                maxEntityTokens = params.queryParam.maxEntityTokens,
                maxRelationTokens = params.queryParam.maxRelationTokens,
                maxTotalTokens = maxTotalTokens,
                hlKeywords = params.queryParam.hlKeywords.joinToString(", "),
                llKeywords = params.queryParam.llKeywords.joinToString(", "),
                userPrompt = params.queryParam.userPrompt ?: "",
                enableRerank = params.queryParam.enableRerank,
            )
        saveToCache(
            params.hashingKv,
            CacheData(
                argsHash = argsHash,
                content = content,
                prompt = userQuery,
                mode = params.queryParam.mode,
                cacheType = "query",
                queryParam = queryParamDict,
                historyMessages = params.queryParam.conversationHistory,
            ),
        )
    }
}

private suspend fun saveToCache(
    hashingKv: BaseKVStorage?,
    cacheData: CacheData,
) {
    if (hashingKv == null) return
    hashingKv.upsert(
        mapOf(
            cacheData.argsHash to
                mapOf(
                    "content" to cacheData.content,
                    "prompt" to cacheData.prompt,
                    "mode" to cacheData.mode,
                    "cache_type" to cacheData.cacheType,
                    "queryparam" to cacheData.queryParam,
                    "history_messages" to cacheData.historyMessages,
                    // Unix timestamp in seconds
                    "create_time" to System.currentTimeMillis() / 1000,
                ).filterValues { it != null }.mapValues { it.value!! },
        ),
    )
}

/**
 * Removes think tags from the given text.
 * @param text The text to remove the tags from.
 * @return The text without the tags.
 */
fun removeThinkTags(text: String): String {
    // This is a simplified placeholder. In Python, it would remove specific XML-like tags.
    // Assuming for now that the LLM is not generating these tags in Kotlin or they are removed differently.
    return text.replace("<THINK>", "").replace("</THINK>", "")
}

/**
 * Performs a naive query.
 * @param params The parameters for the query.
 * @return The query result.
 */
suspend fun naiveQuery(params: NaiveQueryParams): QueryResult? =
    runNaiveQuery(
        params.copy(
            queryParam =
                params.queryParam.copy(
                    conversationHistory =
                        params.queryParam.conversationHistory.map {
                            it.toMap()
                        },
                ),
        ),
    )

private suspend fun runNaiveQuery(params: NaiveQueryParams): QueryResult? {
    if (params.query.isBlank()) return QueryResult(content = Prompts.FAIL_RESPONSE)

    val model = resolveNaiveModel(params) ?: return QueryResult(content = "Error: No LLM model configured.")
    val chunks = getVectorContext(params.query, params.chunksVdb, params.queryParam)
    if (chunks.isEmpty()) return null

    val rankedChunks = rerankChunks(params.query, chunks, params.queryParam, params.globalConfig)
    if (rankedChunks.isEmpty()) return null
    val annotated = attachContextHeadings(rankedChunks, params.globalConfig, params.textChunksDb, params.tokenizer)
    val promptContext =
        try {
            buildNaivePromptContext(params, annotated, chunks.size)
        } catch (_: QueryBudgetExceeded) {
            return QueryResult(content = QUERY_BUDGET_EXCEEDED)
        } ?: return QueryResult(content = Prompts.FAIL_RESPONSE)
    if (params.queryParam.onlyNeedPrompt) return QueryResult(content = promptContext.promptContent, rawData = promptContext.rawData)
    if (params.queryParam.onlyNeedContext) return QueryResult(content = promptContext.contextContent, rawData = promptContext.rawData)

    if (params.queryParam.conversationHistory.isEmpty() && params.globalConfig["enable_llm_cache"] == true) {
        val cached = params.hashingKv?.getById(promptContext.argsHash)?.get("content") as? String
        if (cached != null) return QueryResult(content = cached, rawData = promptContext.rawData)
    }

    return if (params.queryParam.stream) {
        streamNaiveQuery(params, model, promptContext)
    } else {
        runNaiveQuery(params, model, promptContext)
    }
}

private fun resolveNaiveModel(params: NaiveQueryParams): ChatModel? {
    val model = params.chatModel ?: params.globalConfig["llm_model_func"] as? ChatModel
    if (model == null) {
        logger.error { "No ChatModel provided for naiveQuery" }
    }
    return model
}

private data class PromptContext(
    val rawData: Map<String, Any?>,
    val contextContent: String,
    val sysPrompt: String,
    val userQuery: String,
    val argsHash: String,
    val maxTotalTokens: Int,
    val promptContent: String,
)

private class QueryBudgetExceeded : IllegalArgumentException()

private fun buildNaivePromptContext(
    params: NaiveQueryParams,
    chunks: List<Map<String, Any?>>,
    totalChunksFound: Int,
): PromptContext? {
    val requested = params.queryParam.maxTotalTokens
    val maxTotalTokens = minOf(requested, (params.globalConfig["max_total_tokens"] as? Number)?.toInt() ?: DEFAULT_MAX_TOTAL_TOKENS)
    val template = params.systemPrompt?.takeIf { it.isNotEmpty() } ?: Prompts.NAIVE_RAG_RESPONSE
    val rendered =
        fitQueryContext(
            chunks,
            params.query,
            maxTotalTokens,
            params.tokenizer,
            history = params.queryParam.conversationHistory,
            renderContext = { rows, references ->
                renderQueryTemplate(Prompts.NAIVE_QUERY_CONTEXT, mapOf("text_chunks_str" to rows, "reference_list_str" to references))
            },
            renderPrompt = { context -> renderQuerySystemPrompt(template, params.queryParam, params.globalConfig, context) },
        ) ?: throw QueryBudgetExceeded()
    if (rendered.chunks.isEmpty()) return null
    return PromptContext(
        rawData = buildRawData(totalChunksFound, rendered.chunks, rendered.references),
        contextContent = rendered.context,
        sysPrompt = rendered.prompt,
        userQuery = params.query,
        argsHash = computeArgsHash(params, maxTotalTokens, rendered.prompt),
        maxTotalTokens = maxTotalTokens,
        promptContent = previewAnswerPrompt(rendered.prompt, params.query),
    )
}

private fun buildRawData(
    totalChunksFound: Int,
    processedChunksWithRefIds: List<Map<String, Any?>>,
    referenceList: List<Map<String, String>>,
): Map<String, Any?> =
    convertToJsonFormat(
        emptyList(),
        emptyList(),
        processedChunksWithRefIds,
        referenceList,
        "naive",
        metadata =
            mapOf(
                "keywords" to mapOf("high_level" to emptyList<String>(), "low_level" to emptyList<String>()),
                "processing_info" to
                    mapOf(
                        "total_chunks_found" to totalChunksFound,
                        "final_chunks_count" to processedChunksWithRefIds.size,
                    ),
            ),
    )

private fun computeArgsHash(
    params: NaiveQueryParams,
    maxTotalTokens: Int,
    systemPrompt: String,
): String =
    computeMd5(
        listOf(
            params.queryParam.mode,
            params.query,
            params.queryParam.responseType ?: "",
            params.queryParam.topK.toString(),
            params.queryParam.chunkTopK.toString(),
            params.queryParam.maxEntityTokens.toString(),
            params.queryParam.maxRelationTokens.toString(),
            maxTotalTokens.toString(),
            params.queryParam.userPrompt ?: "",
            params.queryParam.enableRerank.toString(),
            computeMd5(systemPrompt),
        ).joinToString("|"),
    )

private suspend fun streamNaiveQuery(
    params: NaiveQueryParams,
    model: ChatModel,
    promptContext: PromptContext,
): QueryResult {
    val streamingModel = params.streamingChatModel ?: model as? StreamingChatModel
    if (streamingModel == null) {
        logger.error { "Streaming is requested but the model does not support it." }
        return QueryResult(content = "Error: Streaming not supported by model.")
    }
    val messages = buildAnswerMessages(promptContext.sysPrompt, promptContext.userQuery, params.queryParam.conversationHistory)
    val response =
        streamAnswer(streamingModel, messages) { content ->
            saveQueryCache(params, promptContext.argsHash, content, promptContext.userQuery, promptContext.maxTotalTokens)
        }
    return QueryResult(responseIterator = response, rawData = promptContext.rawData, isStreaming = true)
}

private suspend fun runNaiveQuery(
    params: NaiveQueryParams,
    model: ChatModel,
    promptContext: PromptContext,
): QueryResult {
    val messages = buildAnswerMessages(promptContext.sysPrompt, promptContext.userQuery, params.queryParam.conversationHistory)
    val response =
        try {
            model.chat(messages)
        } catch (e: IllegalStateException) {
            logger.error(e) { "Illegal state generating response in naiveQuery" }
            return QueryResult(content = "Error generating response.", rawData = promptContext.rawData)
        } catch (e: IllegalArgumentException) {
            logger.error(e) { "Invalid input generating response in naiveQuery" }
            return QueryResult(content = "Error generating response.", rawData = promptContext.rawData)
        }
    val text = stripEchoedPrompt(response.aiMessage()?.text().orEmpty(), promptContext.sysPrompt, promptContext.userQuery)
    if (response.finishReason() != FinishReason.LENGTH) {
        saveQueryCache(params, promptContext.argsHash, text, promptContext.userQuery, promptContext.maxTotalTokens)
    }
    return QueryResult(content = text, rawData = promptContext.rawData)
}
