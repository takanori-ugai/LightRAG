package lightrag.api.routers

import io.ktor.serialization.kotlinx.json.json
import io.ktor.server.application.install
import io.ktor.server.engine.embeddedServer
import io.ktor.server.netty.Netty
import io.ktor.server.plugins.contentnegotiation.ContentNegotiation
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.runBlocking
import lightrag.TestEmbeddings
import lightrag.core.LightRAG
import lightrag.services.StorageManager
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import kotlin.test.assertEquals
import kotlin.test.assertNull

class GraphRegistrationTest {
    @get:Rule
    val directory = TemporaryFolder()

    @Test
    fun `relation weight is validated before graph or tracking writes`() =
        runBlocking {
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = emptyMap())
            manager.initialize()
            val graph = manager.graphStorage
            graph.upsertNode("A", mapOf("entity_id" to "A"))
            graph.upsertNode("B", mapOf("entity_id" to "B"))
            val rag = mockk<LightRAG>()
            every { rag.storageManager } returns manager
            val server =
                embeddedServer(Netty, host = "127.0.0.1", port = 0) {
                    install(ContentNegotiation) { json() }
                    configureGraphRoutes(rag)
                }.start()
            try {
                val client = HttpClient.newHttpClient()
                val port =
                    server.engine
                        .resolvedConnectors()
                        .single()
                        .port

                fun post(
                    action: String,
                    body: String,
                ): HttpResponse<String> {
                    val request =
                        HttpRequest
                            .newBuilder(URI.create("http://127.0.0.1:$port/graph/relation/$action"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString(body))
                            .build()
                    return client.send(request, HttpResponse.BodyHandlers.ofString())
                }
                val create = """{"source_entity":"A","target_entity":"B","relation_data":%s}"""
                val edit = """{"source_id":"A","target_id":"B","updated_data":%s}"""
                val invalid = post("create", create.format("""{"source_id":"chunk","weight":"0.5"}"""))
                assertEquals(400, invalid.statusCode(), invalid.body())
                assertNull(graph.getEdge("A", "B"))
                assertNull(manager.relationChunks.getById("A#B"))

                val accepted = post("create", create.format("""{"weight":"0.5"}"""))
                assertEquals(200, accepted.statusCode(), accepted.body())
                assertEquals("0.5", graph.getEdge("A", "B")?.get("weight"))
                val rejected = post("edit", edit.format("""{"source_id":"chunk"}"""))
                assertEquals(400, rejected.statusCode(), rejected.body())
                assertEquals("", graph.getEdge("A", "B")?.get("source_id"))
                assertEquals(emptyList<String>(), manager.relationChunks.getById("A#B")?.get("chunk_ids"))
            } finally {
                server.stop(0, 1000)
                manager.close(persistSnapshots = false)
            }
        }
}
