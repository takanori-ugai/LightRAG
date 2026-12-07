package lightrag.core

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.response.ChatResponse
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.runBlocking
import lightrag.services.IngestionService
import lightrag.services.QueryService
import lightrag.services.StorageManager
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertSame

class LightRAGQueryTest {
    private val ingestionService = mockk<IngestionService>(relaxed = true)
    private val queryService = mockk<QueryService>(relaxed = true)
    private val storageManager = mockk<StorageManager>(relaxed = true)

    @Test
    fun `query delegates to QueryService`() =
        runBlocking {
            val expected = QueryResult(content = "hello")
            coEvery { queryService.query(any(), any()) } returns expected

            val rag = LightRAG(ingestionService, queryService, storageManager)
            val result = rag.query("Hi", QueryParam(mode = "naive"))

            assertSame(expected, result)
            coVerify { queryService.query("Hi", any()) }
        }

    @Test
    fun `query forwards a custom system template through the core API`() =
        runBlocking {
            val param = QueryParam(mode = "mix", onlyNeedPrompt = true)
            val template = "Custom {context_data}"
            val expected = QueryResult(content = "preview")
            coEvery { queryService.query("question", param, template) } returns expected
            assertSame(expected, LightRAG(ingestionService, queryService, storageManager).query("question", param, template))
        }

    @Test
    fun `bypass sends the custom system prompt and history followed by the normalized question`() =
        runBlocking {
            val model = mockk<ChatModel>()
            val expected = listOf<ChatMessage>(SystemMessage("Custom"), AiMessage("Earlier answer"), UserMessage("Next?"))
            every { model.chat(expected) } returns ChatResponse.builder().aiMessage(AiMessage("Answer")).build()
            val service = QueryService(storageManager, model, null, emptyMap(), { emptyList() }, { "" })
            val rag = LightRAG(ingestionService, service, storageManager)
            val param =
                QueryParam(mode = "bypass", conversationHistory = listOf(mapOf("role" to "assistant", "content" to "Earlier answer")))
            assertEquals("Answer", rag.query("  Next?\n", param, "Custom")?.content)
        }

    @Test
    fun `insert delegates to IngestionService`() =
        runBlocking {
            coEvery { ingestionService.insert(any<String>(), any()) } returns "track-id"

            val rag = LightRAG(ingestionService, queryService, storageManager)
            val trackId = rag.insert("text")

            assertEquals("track-id", trackId)
            coVerify { ingestionService.insert("text", null) }
        }
}
