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
}
