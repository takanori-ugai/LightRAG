package lightrag.operate

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.StreamingChatModel
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.slot
import kotlinx.coroutines.runBlocking
import lightrag.core.QueryParam
import lightrag.core.types.BaseKVStorage
import lightrag.core.types.BaseVectorStorage
import lightrag.utils.Prompts
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/** Unit tests validating naive query behavior, caching, and streaming paths. */
class NaiveQueryTest {
    private fun defaultParams(
        query: String = "What is AI?",
        chatModel: ChatModel? = mockk(),
        chunks: List<Map<String, Any?>> = listOf(mapOf("content" to "AI is Artificial Intelligence", "reference_id" to "ref1")),
        tokenizer: (String) -> List<Int> = { it.map { c -> c.code } },
        decoder: (List<Int>) -> String = { list -> list.map { it.toChar() }.joinToString("") },
        globalConfig: Map<String, Any?> = emptyMap(),
        onlyNeedContext: Boolean = false,
        onlyNeedPrompt: Boolean = false,
        stream: Boolean = false,
        hashingKv: BaseKVStorage? = null,
    ): NaiveQueryParams {
        val chunksVdb = mockk<BaseVectorStorage>()
        coEvery { chunksVdb.query(any(), any(), any()) } returns
            chunks.map {
                it.filterValues { v -> v != null }.mapValues { entry -> entry.value!! }
            }
        every { chunksVdb.cosineBetterThanThreshold } returns 0.8

        return NaiveQueryParams(
            query = query,
            chatModel = chatModel,
            globalConfig = globalConfig,
            tokenizer = tokenizer,
            decoder = decoder,
            chunksVdb = chunksVdb,
            queryParam =
                QueryParam(
                    onlyNeedContext = onlyNeedContext,
                    onlyNeedPrompt = onlyNeedPrompt,
                    stream = stream,
                    mode = "naive",
                ),
            hashingKv = hashingKv,
            systemPrompt = null,
        )
    }

    @Test
    fun `returns the no-context answer when the configured ceiling excludes every chunk`() =
        runBlocking {
            val model = mockk<ChatModel>()
            val params =
                defaultParams(
                    chatModel = model,
                    chunks = listOf(mapOf("id" to "one", "content" to "x".repeat(1000))),
                    globalConfig = mapOf("max_total_tokens" to 400),
                ).copy(systemPrompt = "{content_data}")
            assertEquals(lightrag.utils.Prompts.FAIL_RESPONSE, naiveQuery(params)?.content)
            io.mockk.verify(exactly = 0) { model.chat(any<List<ChatMessage>>()) }
        }

    /** Ensures blank queries return the fail response prompt. */
    @Test
    fun `returns fail response when query is blank`() =
        runBlocking {
            val params = defaultParams(query = "")
            val result = naiveQuery(params)
            assertNotNull(result)
            assertEquals(Prompts.FAIL_RESPONSE, result.content)
        }

    /** Verifies an error is surfaced when no chat model is configured. */
    @Test
    fun `returns error when chat model is missing`() =
        runBlocking {
            val params = defaultParams(chatModel = null)
            val result = naiveQuery(params)
            assertNotNull(result)
            assertNotNull(result.content)
            assertTrue(result.content.contains("Error: No LLM model configured"))
        }

    /** Confirms null is returned when no chunks are retrieved for a query. */
    @Test
    fun `returns null when no chunks found`() =
        runBlocking {
            val params = defaultParams(chunks = emptyList())
            val result = naiveQuery(params)
            assertEquals(null, result)
        }

    /** Checks that context-only requests return chunk context and references. */
    @Test
    fun `returns context only when onlyNeedContext is true`() {
        runBlocking {
            val params = defaultParams(onlyNeedContext = true)
            val result = naiveQuery(params)
            assertNotNull(result)
            assertNotNull(result.content)
            assertTrue(result.content.contains("ref1") || result.content.contains("AI is Artificial Intelligence"))
            assertNotNull(result.rawData)
        }
    }

    /** Checks that prompt-only requests return the constructed prompt and references. */
    @Test
    fun `returns prompt only when onlyNeedPrompt is true`() {
        runBlocking {
            val params = defaultParams(onlyNeedPrompt = true)
            val result = naiveQuery(params)
            assertNotNull(result)
            assertNotNull(result.content)
            assertTrue(result.content.contains("---User Query---"))
            assertNotNull(result.rawData)
        }
    }

    private fun mapBackedCache(): BaseKVStorage {
        val rows = mutableMapOf<String, Map<String, Any>>()
        return mockk<BaseKVStorage>().also { cache ->
            coEvery { cache.getById(any()) } answers { rows[firstArg<String>()] }
            coEvery { cache.upsert(any()) } answers { rows.putAll(firstArg()) }
        }
    }

    @Test
    fun `returns cached result after writing the answer`() =
        runBlocking {
            val cache = mapBackedCache()
            val model = mockk<ChatModel>()
            every { model.chat(any<List<ChatMessage>>()) } returns ChatResponse.builder().aiMessage(AiMessage("Stored answer")).build()
            val params = defaultParams(globalConfig = mapOf("enable_llm_cache" to true), hashingKv = cache, chatModel = model)

            repeat(2) { assertEquals("Stored answer", naiveQuery(params)?.content) }
            io.mockk.verify(exactly = 1) { model.chat(any<List<ChatMessage>>()) }
        }

    @Test
    fun `uses chunk limit independently of graph limit and skips disabled cache`() =
        runBlocking {
            val cache = mockk<BaseKVStorage>()
            val model = mockk<ChatModel>()
            every { model.chat(any<List<ChatMessage>>()) } returns ChatResponse.builder().aiMessage(AiMessage("fresh")).build()
            val params = defaultParams(chatModel = model, hashingKv = cache)
            val result = naiveQuery(params.copy(queryParam = params.queryParam.copy(topK = 1, chunkTopK = 5)))
            assertEquals("fresh", result?.content)
            coVerify(exactly = 1) { params.chunksVdb.query(params.query, 5, any()) }
            coVerify(exactly = 0) { cache.getById(any()) }
        }

    @Test
    fun `cached answer retains fresh rerank scores in its query data`() =
        runBlocking {
            val cache = mapBackedCache()
            val model = mockk<ChatModel>()
            every { model.chat(any<List<ChatMessage>>()) } returns ChatResponse.builder().aiMessage(AiMessage("Cached answer")).build()
            val params =
                defaultParams(
                    chunks = listOf(mapOf("id" to "one", "content" to "First"), mapOf("id" to "two", "content" to "Second")),
                    hashingKv = cache,
                    chatModel = model,
                    globalConfig =
                        mapOf(
                            "enable_llm_cache" to true,
                            "rerank_model_func" to ChunkReranker { _, _ -> listOf(RerankScore(1, 0.9), RerankScore(0, 0.7)) },
                        ),
                )
            assertEquals("Cached answer", naiveQuery(params)?.content)
            val result = assertNotNull(naiveQuery(params))
            assertEquals("Cached answer", result.content)
            io.mockk.verify(exactly = 1) { model.chat(any<List<ChatMessage>>()) }
            val data = result.rawData?.get("data") as Map<*, *>
            val chunks = (data["chunks"] as List<*>).map { it as Map<*, *> }
            assertEquals(listOf("two", "one"), chunks.map { it["chunk_id"] })
            assertEquals(listOf(0.9, 0.7), chunks.map { it["rerank_score"] })
        }

    @Test
    fun `context and prompt previews use the same records and never include a partial chunk`() =
        runBlocking {
            val params =
                defaultParams(
                    onlyNeedContext = true,
                    chunks =
                        listOf(
                            mapOf("id" to "first", "content" to "Complete citation", "file_path" to "one.txt"),
                            mapOf("id" to "second", "content" to "Oversized fragment " + "x".repeat(600), "file_path" to "two.txt"),
                        ),
                    globalConfig = mapOf("user_prompt_prefix" to "Prefix {content_data}"),
                )
            val limited =
                params.copy(
                    systemPrompt = "{user_prompt}\n{content_data}",
                    queryParam = params.queryParam.copy(maxTotalTokens = 700),
                )
            val context = assertNotNull(naiveQuery(limited))
            val prompt = assertNotNull(naiveQuery(limited.copy(queryParam = limited.queryParam.copy(onlyNeedPrompt = true))))
            assertEquals(context.rawData, prompt.rawData)
            assertEquals(listOf("one.txt"), context.referenceList.map { it["file_path"] })
            assertTrue(context.content.orEmpty().contains("Complete citation"))
            assertTrue("Oversized fragment" !in context.content.orEmpty())
            assertTrue(prompt.content.orEmpty().contains("Prefix {content_data}"))
        }

    /** Confirms the LLM is invoked and its response is surfaced when no cache exists. */
    @Test
    fun `calls LLM and returns its response`() =
        runBlocking {
            val mockModel = mockk<ChatModel>()
            every { mockModel.chat(any<List<ChatMessage>>()) } returns ChatResponse.builder().aiMessage(AiMessage("LLM answer")).build()
            val params = defaultParams(chatModel = mockModel)
            val result = naiveQuery(params)
            assertNotNull(result)
            assertNotNull(result.content)
            assertTrue(result.content.contains("LLM answer"))
        }

    /** Verifies streaming responses are produced when a streaming-capable model is provided. */
    @Test
    fun `returns streaming response when stream is true and model supports it`() =
        runBlocking {
            val streamingModel = mockk<ChatModel>(moreInterfaces = arrayOf(StreamingChatModel::class))
            val streamingModelCast = streamingModel as StreamingChatModel

            val handlerSlot = slot<StreamingChatResponseHandler>()
            every { streamingModelCast.chat(any<List<ChatMessage>>(), capture(handlerSlot)) } answers {
                handlerSlot.captured.onPartialResponse("token1")
                handlerSlot.captured.onCompleteResponse(ChatResponse.builder().aiMessage(AiMessage("streamed")).build())
            }

            val params = defaultParams(chatModel = streamingModel, stream = true)
            val result = naiveQuery(params)
            assertNotNull(result)
            assertTrue(result.isStreaming)
        }
}
