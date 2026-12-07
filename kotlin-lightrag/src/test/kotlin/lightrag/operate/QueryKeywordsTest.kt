package lightrag.operate

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.request.ResponseFormat
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.output.FinishReason
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.slot
import io.mockk.verify
import kotlinx.coroutines.runBlocking
import lightrag.core.QueryParam
import lightrag.core.types.BaseKVStorage
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class QueryKeywordsTest {
    @Test
    fun `decodes framed mixed keyword output and keeps comma-containing array phrases`() {
        val value =
            parseKeywordResponse(
                """
                <think>{"high_level_keywords":["Do not use"]}</think>
                Result:
                ```json
                {"high_level_keywords":" trade; exports\ntrade ",
                 "low_level_keywords":["Paris, France",42," tariffs ",null],}
                ```
                """.trimIndent(),
            )
        assertEquals(listOf("trade", "exports") to listOf("Paris, France", "tariffs"), value)
        assertEquals(listOf("legacy") to emptyList(), parseKeywordResponse("""{"highLevelKeywords":["legacy"]}"""))
        assertEquals(null, parseKeywordResponse("""{"entities":["not keywords"]}"""))
    }

    @Test
    fun `explicit keywords skip provider and cache and keep phrases intact`() =
        runBlocking {
            val model = mockk<ChatModel>()
            val store = mockk<BaseKVStorage>()
            val expansion = QueryKeywords(model, store, mapOf("enable_llm_cache" to true))
            val expected = listOf("Paris, France") to emptyList<String>()
            assertEquals(expected, expansion.resolve("Question", QueryParam(hlKeywords = listOf(" Paris, France ", ""))))
            coVerify(exactly = 0) { store.getById(any()) }
            verify(exactly = 0) { model.chat(any<ChatRequest>()) }
        }

    @Test
    fun `keyword cache depends on the query and expansion config and ignores conversation or answer instructions`() =
        runBlocking {
            val model = mockk<ChatModel>()
            val store = mockk<BaseKVStorage>()
            val data = mutableMapOf<String, Map<String, Any>>()
            coEvery { store.getById(any()) } answers { data[firstArg<String>()] }
            coEvery { store.upsert(any()) } answers { data.putAll(firstArg()) }
            val input = slot<ChatRequest>()
            every { model.chat(capture(input)) } returns
                ChatResponse
                    .builder()
                    .aiMessage(
                        AiMessage("""{"high_level_keywords":["trade"],"low_level_keywords":["tariffs"]}"""),
                    ).build()
            val expansion =
                QueryKeywords(
                    model,
                    store,
                    mapOf(
                        "enable_llm_cache" to true,
                        "language" to "Japanese",
                        "keyword_model_id" to "test-model",
                    ),
                )
            val param = QueryParam(mode = "mix", userPrompt = "answer policy")
            val first = expansion.resolve("What changed?", param)
            assertEquals(listOf("trade") to listOf("tariffs"), first)
            assertEquals(
                first,
                expansion.resolve(
                    "What changed?",
                    param.copy(
                        userPrompt = "another policy",
                        conversationHistory = listOf(mapOf("role" to "assistant", "content" to "unrelated history")),
                    ),
                ),
            )
            verify(exactly = 1) { model.chat(any<ChatRequest>()) }
            val prompt = (input.captured.messages().single() as UserMessage).singleText()
            assertEquals(ResponseFormat.JSON, input.captured.responseFormat())
            assertTrue(prompt.contains("User Query: What changed?"))
            assertTrue(prompt.contains("<high_level_keyword>"))
            assertTrue(prompt.contains("Japanese"))
            assertFalse(prompt.contains("answer policy"))
            assertFalse(prompt.contains("unrelated history"))
        }

    @Test
    fun `partial keyword results are not cached when generation reached its output limit`() =
        runBlocking {
            val model = mockk<ChatModel>()
            val store = mockk<BaseKVStorage>()
            every { model.chat(any<ChatRequest>()) } returns
                ChatResponse
                    .builder()
                    .aiMessage(AiMessage("""{"low_level_keywords":["partial"]}"""))
                    .finishReason(FinishReason.LENGTH)
                    .build()
            coEvery { store.getById(any()) } returns null
            val expansion = QueryKeywords(model, store, mapOf("enable_llm_cache" to true, "keyword_model_id" to "test-model"))
            assertEquals(emptyList<String>() to listOf("partial"), expansion.resolve("Question", QueryParam()))
            coVerify(exactly = 0) { store.upsert(any()) }
        }

    @Test
    fun `repairs unquoted tokens and incomplete keyword arrays on the JVM`() =
        runBlocking {
            val model = mockk<ChatModel>()
            every { model.chat(any<ChatRequest>()) } returns
                ChatResponse
                    .builder()
                    .aiMessage(AiMessage("{high_level_keywords: [business, 'trade'], low_level_keywords: [tariffs"))
                    .build()
            val expansion = QueryKeywords(model, null, mapOf("keyword_model_id" to "test-model"))
            assertEquals(listOf("business", "trade") to listOf("tariffs"), expansion.resolve("Question", QueryParam()))
        }
}
