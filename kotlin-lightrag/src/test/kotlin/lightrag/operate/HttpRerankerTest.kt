package lightrag.operate

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Test
import java.net.InetSocketAddress
import java.net.URI
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicInteger
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class HttpRerankerTest {
    @Test
    fun `Aliyun uses nested payload and skips individual invalid provider rows`() =
        runBlocking {
            endpoint(
                """
                {"output":{"results":[{"index":1,"relevance_score":"0.9"},{"index":true,"relevance_score":1},
                {"index":0,"relevance_score":"NaN"},false,{"index":22,"relevance_score":1},{"index":0,"relevance_score":0.6}]}}
                """.trimIndent(),
            ) { url, requests ->
                val reranker = HttpChunkReranker(url, "test-model", binding = RerankBinding.ALIYUN)
                assertEquals(listOf(RerankScore(1, 0.9), RerankScore(0, 0.6)), reranker.rerank("query", listOf("a", "b"), 2))
                val request = requests.remove()
                assertEquals(
                    "query",
                    request
                        .getValue("input")
                        .jsonObject
                        .getValue("query")
                        .jsonPrimitive.content,
                )
                val parameters = request.getValue("parameters").jsonObject
                assertEquals("2", parameters.getValue("top_n").jsonPrimitive.content)
                assertEquals("false", parameters.getValue("return_documents").jsonPrimitive.content)
            }
        }

    @Test
    fun `window scores aggregate by original candidate before applying top n`() =
        runBlocking {
            endpoint(
                """{"results":[{"index":0,"relevance_score":0.1},{"index":1,"relevance_score":0.9},
                {"index":2,"relevance_score":0.8},{"index":3,"relevance_score":0.5}]}""",
            ) { url, requests ->
                val reranker = HttpChunkReranker(url, "test-model", maxTokensPerDocument = 1)
                assertEquals(
                    listOf(RerankScore(0, 0.9), RerankScore(1, 0.5)),
                    reranker.rerank("query", listOf("alpha beta gamma", "delta"), 2),
                )
                val request = requests.remove()
                assertNull(request["top_n"])
                assertEquals(4, request.getValue("documents").jsonArray.size)
            }
        }

    @Test
    fun `Jina sends flat payload with top n and omits document text from response`() =
        runBlocking {
            endpoint("""{"results":[{"index":1,"relevance_score":0.9}]}""") { url, requests ->
                val reranker = configuredReranker(mapOf("RERANK_BINDING" to "jina", "RERANK_BINDING_HOST" to url.toString()))
                assertEquals(listOf(RerankScore(1, 0.9)), reranker?.rerank("query", listOf("a", "b"), 1))
                val request = requests.remove()
                assertEquals("1", request.getValue("top_n").jsonPrimitive.content)
                assertEquals("false", request.getValue("return_documents").jsonPrimitive.content)
                assertTrue(
                    request
                        .getValue("model")
                        .jsonPrimitive.content
                        .startsWith("jina-"),
                )
            }
        }

    @Test
    fun `explicit null disables host and invalid Cohere token limits fail at configuration time`() {
        assertNull(configuredReranker(mapOf("RERANK_BINDING" to "null", "RERANK_BINDING_HOST" to "http://localhost/rerank")))
        assertFailsWith<IllegalArgumentException> {
            configuredReranker(mapOf("RERANK_BINDING" to "cohere", "RERANK_MAX_TOKENS_PER_DOC" to "0"))
        }
    }

    @Test
    fun `retries a transient HTTP failure before falling back`() =
        runBlocking {
            endpoint("""{"results":[{"index":0,"relevance_score":0.9}]}""", statuses = listOf(503, 200)) { url, requests ->
                val reranker = HttpChunkReranker(url, "test-model")
                assertEquals(listOf(RerankScore(0, 0.9)), reranker.rerank("query", listOf("a"), 1))
                assertEquals(2, requests.size)
            }
        }

    private suspend fun endpoint(
        body: String,
        statuses: List<Int> = listOf(200),
        block: suspend (URI, LinkedBlockingQueue<JsonObject>) -> Unit,
    ) {
        val requests = LinkedBlockingQueue<JsonObject>()
        val requestIndex = AtomicInteger()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/rerank") { exchange ->
            exchange.use {
                requests.add(Json.parseToJsonElement(it.requestBody.bufferedReader().readText()).jsonObject)
                val bytes = body.toByteArray()
                val status = statuses.getOrElse(requestIndex.getAndIncrement()) { statuses.last() }
                it.sendResponseHeaders(status, bytes.size.toLong())
                it.responseBody.write(bytes)
            }
        }
        server.start()
        try {
            block(URI.create("http://127.0.0.1:${server.address.port}/rerank"), requests)
        } finally {
            server.stop(0)
        }
    }
}
