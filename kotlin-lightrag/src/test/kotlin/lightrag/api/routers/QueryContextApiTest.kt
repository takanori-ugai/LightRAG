package lightrag.api.routers

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.response.ChatResponse
import io.ktor.serialization.kotlinx.json.json
import io.ktor.server.application.install
import io.ktor.server.engine.embeddedServer
import io.ktor.server.netty.Netty
import io.ktor.server.plugins.contentnegotiation.ContentNegotiation
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import lightrag.core.LightRAG
import lightrag.core.QueryParam
import lightrag.core.QueryResult
import lightrag.services.StorageManager
import org.junit.Test
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class QueryContextApiTest {
    @Test
    fun `query forwards context limits and returns requested references`() =
        runBlocking {
            val rag = mockk<LightRAG>()
            coEvery { rag.query("question", any()) } coAnswers {
                val param = secondArg<QueryParam>()
                assertTrue(param.onlyNeedPrompt)
                assertTrue(param.disableUserPromptPrefix)
                assertEquals(1234, param.maxTotalTokens)
                assertEquals(100, param.maxEntityTokens)
                assertEquals(200, param.maxRelationTokens)
                assertEquals("Custom", param.userPrompt)
                assertEquals(listOf("Paris, France"), param.hlKeywords)
                assertEquals(listOf(mapOf("role" to "assistant", "content" to "Earlier answer")), param.conversationHistory)
                QueryResult(
                    content = "Rendered prompt",
                    rawData = mapOf("data" to mapOf("references" to listOf(mapOf("reference_id" to "1", "file_path" to "source.txt")))),
                )
            }

            val server =
                embeddedServer(Netty, host = "127.0.0.1", port = 0) {
                    install(ContentNegotiation) { json() }
                    configureQueryRoutes(rag)
                }.start()
            try {
                val port =
                    server.engine
                        .resolvedConnectors()
                        .single()
                        .port
                val request =
                    HttpRequest
                        .newBuilder(URI.create("http://127.0.0.1:$port/query"))
                        .header("Content-Type", "application/json")
                        .POST(
                            HttpRequest.BodyPublishers.ofString(
                                """{"query":"question","only_need_prompt":true,"max_total_tokens":1234,"max_entity_tokens":100,
                        "max_relation_tokens":200,"user_prompt":"Custom","disable_user_prompt_prefix":true,"include_references":true,
                        "conversation_history":[{"role":"assistant","content":"Earlier answer"}],
                        "hl_keywords":["Paris, France"],"high_level_keywords":["ignored"]}""",
                            ),
                        ).build()
                val response = HttpClient.newHttpClient().send(request, HttpResponse.BodyHandlers.ofString())
                assertEquals(200, response.statusCode(), response.body())
                val payload = Json.parseToJsonElement(response.body()).jsonObject
                assertEquals("Rendered prompt", payload.getValue("response").jsonPrimitive.content)
                val reference =
                    payload
                        .getValue("references")
                        .jsonArray
                        .single()
                        .jsonObject
                assertEquals("source.txt", reference.getValue("file_path").jsonPrimitive.content)
                val invalid =
                    HttpRequest
                        .newBuilder(request.uri())
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString("""{"query":"ai","mode":"mix"}"""))
                        .build()
                assertEquals(422, HttpClient.newHttpClient().send(invalid, HttpResponse.BodyHandlers.ofString()).statusCode())
                coVerify(exactly = 1) { rag.query(any(), any()) }
            } finally {
                server.stop(0, 1000)
            }
        }

    @Test
    fun `Ollama direct chat preserves roles and sends the last question once`() =
        runBlocking {
            val rag = mockk<LightRAG>()
            every { rag.storageManager } returns mockk<StorageManager>()
            val model = mockk<ChatModel>()
            val messages =
                listOf<ChatMessage>(
                    SystemMessage("Custom system"),
                    UserMessage("First question"),
                    AiMessage("Earlier answer"),
                    UserMessage("Latest question"),
                )
            every { model.chat(messages) } returns ChatResponse.builder().aiMessage(AiMessage("Answer")).build()
            val server =
                embeddedServer(Netty, host = "127.0.0.1", port = 0) {
                    install(ContentNegotiation) { json() }
                    configureOllamaRoutes(rag, model)
                }.start()
            try {
                val port =
                    server.engine
                        .resolvedConnectors()
                        .single()
                        .port
                val request =
                    HttpRequest
                        .newBuilder(URI.create("http://127.0.0.1:$port/api/chat"))
                        .header("Content-Type", "application/json")
                        .POST(
                            HttpRequest.BodyPublishers.ofString(
                                """{"model":"test","system":"Custom system","messages":[{"role":"user","content":"First question"},
                        {"role":"assistant","content":"Earlier answer"},{"role":"user","content":"/bypass Latest question"}]}""",
                            ),
                        ).build()
                val response = HttpClient.newHttpClient().send(request, HttpResponse.BodyHandlers.ofString())
                assertEquals(200, response.statusCode(), response.body())
                assertEquals(
                    "Answer",
                    Json
                        .parseToJsonElement(response.body())
                        .jsonObject
                        .getValue("response")
                        .jsonPrimitive.content,
                )
            } finally {
                server.stop(0, 1000)
            }
        }

    @Test
    fun `Ollama routes expanded multiline input and inline instructions through retrieval`() =
        runBlocking {
            val rag = mockk<LightRAG>()
            every { rag.storageManager } returns mockk<StorageManager>()
            coEvery { rag.query("東京\nの地図", any()) } coAnswers {
                val param = secondArg<QueryParam>()
                assertEquals("local", param.mode)
                assertTrue(param.onlyNeedContext)
                assertEquals("Use bullets", param.userPrompt)
                QueryResult(content = "Retrieved context")
            }
            val server =
                embeddedServer(Netty, host = "127.0.0.1", port = 0) {
                    install(ContentNegotiation) { json() }
                    configureOllamaRoutes(rag, mockk())
                }.start()
            try {
                val port =
                    server.engine
                        .resolvedConnectors()
                        .single()
                        .port
                val request =
                    HttpRequest
                        .newBuilder(URI.create("http://127.0.0.1:$port/api/chat"))
                        .header("Content-Type", "application/json")
                        .POST(
                            HttpRequest.BodyPublishers.ofString(
                                """{"model":"test","messages":[{"role":"user","content":"/localcontext[Use bullets] 東京
の地図"}]}""",
                            ),
                        ).build()
                val http = HttpClient.newHttpClient()
                val response = http.send(request, HttpResponse.BodyHandlers.ofString())
                assertEquals(200, response.statusCode(), response.body())
                assertEquals(
                    "Retrieved context",
                    Json
                        .parseToJsonElement(response.body())
                        .jsonObject
                        .getValue("response")
                        .jsonPrimitive.content,
                )
                val invalid =
                    HttpRequest
                        .newBuilder(request.uri())
                        .header("Content-Type", "application/json")
                        .POST(
                            HttpRequest.BodyPublishers.ofString(
                                """{"model":"test","messages":[{"role":"user","content":"/local[Use bullets]"}]}""",
                            ),
                        ).build()
                assertEquals(400, http.send(invalid, HttpResponse.BodyHandlers.ofString()).statusCode())
                coVerify(exactly = 1) { rag.query(any(), any()) }
            } finally {
                server.stop(0, 1000)
            }
        }
}
