package lightrag.api.routers

import io.ktor.serialization.kotlinx.json.json
import io.ktor.server.application.install
import io.ktor.server.engine.embeddedServer
import io.ktor.server.netty.Netty
import io.ktor.server.plugins.contentnegotiation.ContentNegotiation
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.mockk
import kotlinx.coroutines.runBlocking
import lightrag.core.LightRAG
import org.junit.Test
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class DocumentUploadTest {
    @Test
    fun `multipart file size limit accepts exactly 20 MiB and rejects one extra byte`() =
        runBlocking {
            val rag = mockk<LightRAG>()
            coEvery { rag.insert(any<String>(), "report.txt") } returns "insert-boundary"
            val server =
                embeddedServer(Netty, host = "127.0.0.1", port = 0) {
                    install(ContentNegotiation) { json() }
                    configureDocumentRoutes(rag)
                }.start()
            try {
                val port =
                    server.engine
                        .resolvedConnectors()
                        .single()
                        .port
                val client = HttpClient.newHttpClient()
                val limit = 20 * 1024 * 1024
                val header = "--report\r\nContent-Disposition: form-data; name=\"file\"; filename=\"report.txt\"\r\n\r\n"
                for ((size, expected) in listOf(limit to 200, limit + 1 to 413, limit + 1024 * 1024 to 413)) {
                    val request =
                        HttpRequest
                            .newBuilder(URI.create("http://127.0.0.1:$port/documents/upload"))
                            .header("Content-Type", "multipart/form-data; boundary=report")
                            .POST(
                                HttpRequest.BodyPublishers.ofByteArrays(
                                    listOf(header.toByteArray(), ByteArray(size) { 'a'.code.toByte() }, "\r\n--report--\r\n".toByteArray()),
                                ),
                            ).build()
                    val response = client.send(request, HttpResponse.BodyHandlers.ofString())
                    assertEquals(expected, response.statusCode(), response.body())
                }
                coVerify(exactly = 1) { rag.insert(any<String>(), "report.txt") }
            } finally {
                server.stop(0, 1000)
            }
        }

    @Test
    fun `multipart upload inserts parsed text and returns its tracking identifier`() =
        runBlocking {
            val rag = mockk<LightRAG>()
            coEvery { rag.insert("Parsed report", "report.txt") } returns "insert-test"
            val server =
                embeddedServer(Netty, host = "127.0.0.1", port = 0) {
                    install(ContentNegotiation) { json() }
                    configureDocumentRoutes(rag)
                }.start()
            try {
                val port =
                    server.engine
                        .resolvedConnectors()
                        .single()
                        .port
                val request =
                    HttpRequest
                        .newBuilder(URI.create("http://127.0.0.1:$port/documents/upload"))
                        .header("Content-Type", "multipart/form-data; boundary=report")
                        .POST(
                            HttpRequest.BodyPublishers.ofString(
                                listOf(
                                    "--report",
                                    "Content-Disposition: form-data; name=\"file\"; filename=\"report.txt\"",
                                    "Content-Type: text/plain",
                                    "",
                                    "Parsed report",
                                    "--report--",
                                    "",
                                ).joinToString("\r\n"),
                            ),
                        ).build()
                val response = HttpClient.newHttpClient().send(request, HttpResponse.BodyHandlers.ofString())
                assertEquals(200, response.statusCode(), response.body())
                assertTrue(response.body().contains("insert-test"))
                coVerify(exactly = 1) { rag.insert("Parsed report", "report.txt") }
            } finally {
                server.stop(0, 1000)
            }
        }

    @Test
    fun `delete continues after one document fails and reports all results`() =
        runBlocking {
            val rag = mockk<LightRAG>()
            coEvery { rag.deleteByDocId("first") } returns mapOf("status" to "success", "doc_id" to "first")
            coEvery { rag.deleteByDocId("broken") } throws IllegalStateException("embedding unavailable")
            coEvery { rag.deleteByDocId("last") } returns mapOf("status" to "not_found", "doc_id" to "last")
            val server =
                embeddedServer(Netty, host = "127.0.0.1", port = 0) {
                    install(ContentNegotiation) { json() }
                    configureDocumentRoutes(rag)
                }.start()
            try {
                val port =
                    server.engine
                        .resolvedConnectors()
                        .single()
                        .port
                val request =
                    HttpRequest
                        .newBuilder(URI.create("http://127.0.0.1:$port/documents/delete_document"))
                        .header("Content-Type", "application/json")
                        .method("DELETE", HttpRequest.BodyPublishers.ofString("""{"doc_ids":["first","broken","last"]}"""))
                        .build()
                val result = HttpClient.newHttpClient().send(request, HttpResponse.BodyHandlers.ofString())
                assertEquals(500, result.statusCode(), result.body())
                val rows =
                    kotlinx.serialization.json.Json
                        .decodeFromString<List<Map<String, String>>>(result.body())
                assertEquals(listOf("first", "broken", "last"), rows.map { it["doc_id"] })
                assertEquals(listOf("success", "error", "not_found"), rows.map { it["status"] })
            } finally {
                server.stop(0, 1000)
            }
        }
}
