package lightrag.api.routers

import dev.langchain4j.data.embedding.Embedding
import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.output.Response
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
import lightrag.services.IngestionService
import lightrag.services.StorageManager
import lightrag.utils.computeMd5
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.test.assertEquals
import kotlin.test.assertNull

class GraphRegistrationTest {
    @get:Rule
    val directory = TemporaryFolder()

    @Test
    fun `relation weight is validated before graph or tracking writes`() =
        runBlocking<Unit> {
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = emptyMap())
            manager.initialize()
            val graph = manager.graphStorage
            graph.upsertNode("A", mapOf("entity_id" to "A"))
            graph.upsertNode("B", mapOf("entity_id" to "B"))
            withGraphRoutes(manager) { post ->
                val create = """{"source_entity":"A","target_entity":"B","relation_data":%s}"""
                val edit = """{"source_id":"A","target_id":"B","updated_data":%s}"""
                val invalid = post("relation/create", create.format("""{"source_id":"chunk","weight":"0.5"}"""))
                assertEquals(400, invalid.statusCode(), invalid.body())
                assertNull(graph.getEdge("A", "B"))
                assertNull(manager.relationChunks.getById("A#B"))

                val accepted = post("relation/create", create.format("""{"weight":"0.5"}"""))
                assertEquals(200, accepted.statusCode(), accepted.body())
                assertEquals("0.5", graph.getEdge("A", "B")?.get("weight"))
                val rejected = post("relation/edit", edit.format("""{"source_id":"chunk"}"""))
                assertEquals(400, rejected.statusCode(), rejected.body())
                assertEquals("", graph.getEdge("A", "B")?.get("source_id"))
                assertEquals(emptyList<String>(), manager.relationChunks.getById("A#B")?.get("chunk_ids"))
            }
        }

    @Test
    fun `failed graph creates can be retried without keeping orphaned entity tracking`() =
        runBlocking<Unit> {
            val embedding = TestEmbeddings.mockEmbeddingModel()
            val fail = AtomicBoolean(true)
            every { embedding.embed(match<String> { it.contains("retry me") }) } answers {
                if (fail.get()) error("embedding unavailable")
                Response.from(Embedding(floatArrayOf(1f, 0f)))
            }
            val manager = StorageManager(directory.root.path, embedding, globalConfig = emptyMap())
            manager.initialize()
            manager.graphStorage.upsertNode("A", mapOf("entity_id" to "A"))
            manager.graphStorage.upsertNode("B", mapOf("entity_id" to "B"))
            withGraphRoutes(manager) { post ->
                val entity = """{"entity_name":"C","entity_data":{"description":"retry me","source_id":"chunk"}}"""
                val relation = """{"source_entity":"A","target_entity":"B","relation_data":{"description":"retry me"}}"""
                assertEquals(500, post("entity/create", entity).statusCode())
                assertNull(manager.entityChunks.getById("C"))
                assertEquals(500, post("relation/create", relation).statusCode())
                assertNull(manager.graphStorage.getEdge("A", "B"))
                fail.set(false)
                assertEquals(200, post("entity/create", entity).statusCode())
                assertEquals(200, post("relation/create", relation).statusCode())
                assertEquals(400, post("relation/create", relation).statusCode())
            }
        }

    @Test
    fun `failed relation snapshot can be completed by the matching create`() =
        runBlocking<Unit> {
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = emptyMap())
            manager.initialize()
            val graph = manager.graphStorage
            for (node in listOf("A", "B")) graph.upsertNode(node, mapOf("entity_id" to node))
            val snapshot = File(directory.root, "graph_${graph.namespace}.json")
            check(snapshot.mkdir())
            withGraphRoutes(manager) { post ->
                val create = """{"source_entity":"A","target_entity":"B","relation_data":{"source_id":"chunk"}}"""
                assertEquals(500, post("relation/create", create).statusCode())
                assertEquals("chunk", graph.getEdge("A", "B")?.get("source_id"))
                assertNull(manager.relationChunks.getById("A#B"))
                assertEquals(400, post("relation/create", create.replace("chunk", "different")).statusCode())
                check(snapshot.delete())
                assertEquals(200, post("relation/create", create).statusCode())
                assertEquals(listOf("chunk"), manager.relationChunks.getById("A#B")?.get("chunk_ids"))
                assertEquals(400, post("relation/create", create).statusCode())
            }
        }

    @Test
    fun `unpublished rename cannot overwrite an independently created target`() =
        runBlocking<Unit> {
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = emptyMap())
            manager.initialize()
            val graph = manager.graphStorage
            graph.upsertNode("A", mapOf("entity_id" to "A"))
            val tracking = File(directory.root, "kv_store_entity_chunks.json")
            check(tracking.mkdir())
            withGraphRoutes(manager) { post ->
                val rename = """{"entity_name":"A","updated_data":{"entity_name":"B"},"allow_rename":true}"""
                assertEquals(500, post("entity/edit", rename).statusCode())
                assertNull(graph.getNode("B"))
                check(tracking.delete())
                val create = """{"entity_name":"B","entity_data":{"description":"independent"}}"""
                assertEquals(200, post("entity/create", create).statusCode())
                assertEquals(400, post("entity/edit", rename).statusCode())
                assertEquals("independent", graph.getNode("B")?.get("description"))
                assertEquals("A", graph.getNode("A")?.get("entity_id"))
            }
        }

    @Test
    fun `purge protects new manual entity and relation descriptions`() =
        runBlocking<Unit> {
            val chat = mockk<ChatModel>()
            every { chat.chat(any<ChatRequest>()) } returns
                ChatResponse
                    .builder()
                    .aiMessage(
                        AiMessage.from(
                            """{"entities":[{"name":"A","type":"concept","description":"first"},{"name":"B","type":"concept","description":"second"}],"relations":[{"source":"A","target":"B","description":"link","keywords":"link"}]}""",
                        ),
                    ).build()
            val config = mapOf("llm_model_func" to chat, "entity_extract_max_gleaning" to 0)
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = config)
            manager.initialize()
            val ingestion = IngestionService(manager, config, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
            ingestion.insert("document")
            withGraphRoutes(manager) { post ->
                val node = """{"entity_name":"A","updated_data":{"description":"manual entity"}}"""
                val edge = """{"source_id":"A","target_id":"B","updated_data":{"description":"manual relation"}}"""
                val id = computeMd5("document")
                val entityEdit = post("entity/edit", node)
                assertEquals(200, entityEdit.statusCode(), entityEdit.body())
                assertEquals("conflict", ingestion.deleteByDocId(id)["status"])
                assertEquals("manual entity", manager.graphStorage.getNode("A")?.get("description"))
                // Test the relation guard independently of the entity guard.
                manager.graphStorage.upsertNode("A", mapOf("manual_contribution" to "false"))
                val relationEdit = post("relation/edit", edge)
                assertEquals(200, relationEdit.statusCode(), relationEdit.body())
                assertEquals("conflict", ingestion.deleteByDocId(id)["status"])
                assertEquals("manual relation", manager.graphStorage.getEdge("A", "B")?.get("description"))
            }
        }

    @Test
    fun `rename and multi-source merge resume after target embedding failures`() =
        runBlocking<Unit> {
            val embedding = TestEmbeddings.mockEmbeddingModel()
            val failRename = AtomicBoolean(true)
            val failMerge = AtomicBoolean(true)
            every { embedding.embed("R\nrename") } answers {
                if (failRename.get()) error("embedding unavailable")
                Response.from(Embedding(floatArrayOf(1f, 0f)))
            }
            every { embedding.embed(match<String> { it.endsWith("\nmerge edge") }) } answers {
                if (failMerge.get()) error("embedding unavailable")
                Response.from(Embedding(floatArrayOf(1f, 0f)))
            }
            val manager = StorageManager(directory.root.path, embedding, globalConfig = emptyMap())
            manager.initialize()
            val graph = manager.graphStorage
            for (node in listOf("A", "B", "C", "T", "S")) graph.upsertNode(node, mapOf("entity_id" to node))
            graph.upsertEdge("B", "C", mapOf("description" to "merge edge"))
            withGraphRoutes(manager) { post ->
                val rename = """{"entity_name":"S","updated_data":{"entity_name":"R","description":"rename"},"allow_rename":true}"""
                assertEquals(500, post("entity/edit", rename).statusCode())
                assertEquals("S", graph.getNode("S")?.get("entity_id"))
                failRename.set(false)
                assertEquals(200, post("entity/edit", rename).statusCode())
                assertNull(graph.getNode("S"))
                assertEquals("R", graph.getNode("R")?.get("entity_id"))
                assertEquals("rename", graph.getNode("R")?.get("description"))

                val merge = """{"entities_to_change":["A","B"],"entity_to_change_into":"T"}"""
                assertEquals(500, post("entities/merge", merge).statusCode())
                assertNull(graph.getNode("A"))
                assertEquals("B", graph.getNode("B")?.get("entity_id"))
                failMerge.set(false)
                assertEquals(200, post("entities/merge", merge).statusCode())
                assertNull(graph.getNode("B"))
                assertEquals("merge edge", graph.getEdge("T", "C")?.get("description"))
                assertEquals(200, post("entities/merge", merge).statusCode())
            }
        }

    private suspend fun withGraphRoutes(
        manager: StorageManager,
        block: suspend ((String, String) -> HttpResponse<String>) -> Unit,
    ) {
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
                        .newBuilder(URI.create("http://127.0.0.1:$port/graph/$action"))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(body))
                        .build()
                return client.send(request, HttpResponse.BodyHandlers.ofString())
            }
            block(::post)
        } finally {
            server.stop(0, 1000)
            manager.close(persistSnapshots = false)
        }
    }
}
