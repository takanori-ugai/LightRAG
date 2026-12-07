package lightrag.services

import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.StreamingChatModel
import lightrag.core.QueryParam
import lightrag.core.QueryResult
import lightrag.core.normalizedQueryInput
import lightrag.core.types.BaseKVStorage
import lightrag.operate.NaiveQueryParams
import lightrag.operate.QueryProcessor
import lightrag.operate.buildAnswerMessages
import lightrag.operate.naiveQuery
import lightrag.operate.streamAnswer

/**
 * Routes query requests to the appropriate query processor based on mode (KG-aware, naive, or bypass).
 */
class QueryService(
    private val storageManager: StorageManager,
    private val chatModel: ChatModel,
    private val hashingKv: BaseKVStorage?,
    private val globalConfig: Map<String, Any?>,
    private val tokenizer: (String) -> List<Int>,
    private val decoder: (List<Int>) -> String,
    private val streamingChatModel: StreamingChatModel? = null,
) {
    private val queryProcessor =
        QueryProcessor(
            knowledgeGraphInst = storageManager.chunkEntityRelationGraph,
            entitiesVdb = storageManager.entitiesVdb,
            relationshipsVdb = storageManager.relationshipsVdb,
            textChunksDb = storageManager.textChunks,
            chatModel = chatModel,
            hashingKv = hashingKv,
            globalConfig = globalConfig,
            tokenizer = tokenizer,
            streamingChatModel = streamingChatModel,
        )

    /**
     * Queries the LightRAG system.
     * @param query The query to execute.
     * @param param The query parameters.
     * @param systemPrompt Optional system prompt or RAG prompt template.
     * @return The query result.
     */
    suspend fun query(
        query: String,
        param: QueryParam,
        systemPrompt: String? = null,
    ): QueryResult? {
        val question = normalizedQueryInput(query, param.mode)
        return when (param.mode) {
            "local", "global", "hybrid", "mix" -> {
                queryProcessor.kgQuery(
                    query = question,
                    queryParam = param,
                    systemPrompt = systemPrompt,
                    chunksVdb = storageManager.chunksVdb,
                )
            }

            "naive" -> {
                naiveQuery(
                    NaiveQueryParams(
                        query = question,
                        chunksVdb = storageManager.chunksVdb,
                        queryParam = param,
                        globalConfig = globalConfig,
                        chatModel = chatModel,
                        systemPrompt = systemPrompt,
                        streamingChatModel = streamingChatModel,
                        hashingKv = hashingKv,
                        tokenizer = tokenizer,
                        decoder = decoder,
                        textChunksDb = storageManager.textChunks,
                    ),
                )
            }

            "bypass" -> {
                val messages = buildAnswerMessages(systemPrompt, question, param.conversationHistory)
                val streaming = streamingChatModel ?: chatModel as? StreamingChatModel
                if (param.stream && streaming != null) {
                    QueryResult(responseIterator = streamAnswer(streaming, messages), isStreaming = true)
                } else {
                    QueryResult(
                        content =
                            chatModel
                                .chat(messages)
                                .aiMessage()
                                ?.text()
                                .orEmpty(),
                    )
                }
            }

            else -> {
                error("Query mode was validated before dispatch")
            }
        }
    }
}
