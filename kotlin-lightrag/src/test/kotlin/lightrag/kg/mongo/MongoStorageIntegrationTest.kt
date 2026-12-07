package lightrag.kg.mongo

import com.mongodb.kotlin.client.coroutine.MongoClient
import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.response.ChatResponse
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.firstOrNull
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import lightrag.TestEmbeddings
import lightrag.core.types.DocStatus
import lightrag.core.types.StorageNameSpace
import lightrag.services.IngestionService
import lightrag.services.StorageManager
import lightrag.utils.computeMd5
import org.bson.Document
import org.junit.AfterClass
import org.junit.BeforeClass
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.testcontainers.mongodb.MongoDBAtlasLocalContainer
import java.util.UUID
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class MongoStorageIntegrationTest {
    @get:Rule
    val workingDir = TemporaryFolder()

    private val database = "lightrag_${UUID.randomUUID().toString().replace("-", "")}"
    private val config get() = mapOf("mongo_uri" to mongo.connectionString, "mongo_database" to database)
    private val embedding =
        TestEmbeddings.mockEmbeddingModel().also { model ->
            every { model.dimension() } returns 2
        }

    @Test
    fun `KV writes are visible to a second client and isolated by workspace`() =
        runBlocking {
            val writer = MongoKVStorage("full_docs", "alpha", config, embedding)
            val reader = MongoKVStorage("full_docs", "alpha", config, embedding)
            val isolated = MongoKVStorage("full_docs", "beta", config, embedding)
            withStores(writer, reader, isolated) {
                writer.upsert(mapOf("a" to mapOf("content" to "first"), "b" to mapOf("content" to "second")))
                writer.upsert(mapOf("a" to mapOf("metadata" to mapOf("tokens" to 2))))
                assertEquals(listOf("b", "a"), reader.getByIds(listOf("b", "missing", "a")).map { it["id"] })
                val row = assertNotNull(reader.getById("a"))
                assertEquals("first", row["content"])
                assertEquals(mapOf("tokens" to 2), row["metadata"])
                assertEquals(setOf("missing"), reader.filterKeys(setOf("a", "missing")))
                assertTrue(isolated.isEmpty())
                writer.delete(listOf("a"))
                assertNull(reader.getById("a"))
                assertEquals("success", writer.drop()["status"])
                assertTrue(reader.isEmpty())
            }
        }

    @Test
    fun `document status retains attribution across partial updates and supports server side filters`() =
        runBlocking {
            val statuses = MongoDocStatusStorage("doc_status", "", config, embedding)
            withStores(statuses) {
                statuses.upsert(
                    mapOf(
                        "a" to
                            mapOf(
                                "file_path" to "first.txt",
                                "track_id" to "batch",
                                "updated_at" to "2026-01-01",
                                "chunks_list" to listOf("chunk-a"),
                                "chunks_count" to 1,
                                "metadata" to mapOf("source" to "test"),
                            ),
                        "b" to mapOf("track_id" to "batch", "updated_at" to "2026-01-02"),
                    ),
                )
                statuses.upsert(mapOf("a" to mapOf("status" to DocStatus.PROCESSED.value)))
                val processed = assertNotNull(statuses.getDocsByStatus(DocStatus.PROCESSED)["a"])
                assertEquals(listOf("chunk-a"), processed.chunksList)
                assertEquals(1, processed.chunksCount)
                assertEquals(mapOf("source" to "test"), processed.metadata)
                assertEquals(setOf("a", "b"), statuses.getDocsByTrackId("batch").keys)
                assertEquals(mapOf("pending" to 1, "processed" to 1), statuses.getStatusCounts())
                assertEquals("a", statuses.getDocByFilePath("first.txt")?.get("id"))
                val (page, total) = statuses.getDocsPaginated(page = 2, pageSize = 1)
                assertEquals(2, total)
                assertEquals("a", page.single().first)
                assertEquals(1, statuses.getDocsPaginated(statusFilter = DocStatus.PROCESSED).second)
            }
        }

    @Test
    fun `graph persists nodes and edges and removes incident edges`() =
        runBlocking {
            val graph = MongoGraphStorage("chunk_entity_relation_graph", config, embedding)
            withStores(graph) {
                graph.upsertNode("a", mapOf("description" to "first"))
                graph.upsertNode("b", mapOf("description" to "second"))
                graph.upsertEdge("a", "b", mapOf("description" to "related", "weight" to "1"))
                assertEquals("first", graph.getNode("a")?.get("description"))
                assertTrue(graph.hasEdge("b", "a"))
                graph.deleteNode("a")
                assertFalse(graph.hasNode("a"))
                assertFalse(graph.hasEdge("a", "b"))
                assertTrue(graph.hasNode("b"))
            }
        }

    @Test
    fun `legacy endpoint fallback does not become chunk attribution on ingest and purge`() =
        runBlocking {
            val model = mockk<ChatModel>()
            every { model.chat(any<ChatRequest>()) } returns
                ChatResponse
                    .builder()
                    .aiMessage(
                        AiMessage(
                            """{"entities":[{"name":"A","type":"Concept","description":"first"},
                    {"name":"B","type":"Concept","description":"second"}],
                    "relations":[{"source":"A","target":"B","keywords":"link","description":"evidence"}]}""",
                        ),
                    ).build()
            val settings = config + mapOf("llm_model_func" to model, "entity_extract_max_gleaning" to 0)
            val manager =
                StorageManager(
                    workingDir.root.path,
                    embedding,
                    graphStorageName = "MongoGraphStorage",
                    globalConfig = settings,
                )
            manager.initialize()
            try {
                MongoClient.create(mongo.connectionString).use { client ->
                    val collection =
                        client
                            .getDatabase(database)
                            .getCollection<Document>(System.getenv("MONGO_KG_COLLECTION") ?: "MDB_KG")
                    collection.insertOne(
                        Document("type", "edge")
                            .append("src_id", "A")
                            .append("tgt_id", "B")
                            .append("source_id", "A")
                            .append("target_id", "B"),
                    )
                }
                val service = IngestionService(manager, settings, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
                val content = "document evidence"
                service.insert(content)
                val id = computeMd5(content)
                val chunk = computeMd5("$id:0:$content")
                assertEquals(chunk, manager.graphStorage.getEdge("A", "B")?.get("source_id"))
                assertEquals("success", service.deleteByDocId(id)["status"])
                assertNull(manager.graphStorage.getEdge("A", "B"))
            } finally {
                manager.close(persistSnapshots = false)
            }
        }

    @Test
    fun `vector search ranks real indexed vectors and applies the cosine threshold`() =
        runBlocking {
            val vectors = MongoVectorDBStorage("relationships_vdb", "", config, embedding, 0.8)
            withStores(vectors) {
                vectors.upsert(
                    mapOf(
                        "near" to mapOf("vector" to listOf(1f, 0f), "src_id" to "a", "tgt_id" to "b"),
                        "far" to mapOf("vector" to listOf(0f, 1f), "src_id" to "c", "tgt_id" to "d"),
                    ),
                )
                assertEquals(listOf(1f, 0f), vectors.getVectorsByIds(listOf("near"))["near"])
                assertEquals("c", vectors.getById("far")?.get("src_id"))
                awaitSearchIndex()
                val orthogonalMatches =
                    eventually { vectors.query("query", 2, listOf(0f, 1f)).takeIf { it.isNotEmpty() } }
                assertEquals(listOf("far"), orthogonalMatches.map { it["id"] })
                val matches = eventually { vectors.query("query", 2, listOf(1f, 0f)).takeIf { it.isNotEmpty() } }
                assertEquals(listOf("near"), matches.map { it["id"] })
                assertEquals(1.0, (matches.single()["distance"] as Number).toDouble(), 0.001)
                vectors.deleteEntityRelation("b")
                assertNull(vectors.getById("near"))
                assertNotNull(vectors.getById("far"))
                assertEquals("success", vectors.drop()["status"])
                assertTrue(vectors.query("query", 2, listOf(1f, 0f)).isEmpty())
            }
        }

    private suspend fun awaitSearchIndex() {
        MongoClient.create(mongo.connectionString).use { client ->
            val collection =
                client
                    .getDatabase(database)
                    .getCollection<Document>(mongoCollectionName("", "relationships_vdb"))
            eventually {
                val index = collection.listSearchIndexes(Document::class.java).name("lightrag_vector").firstOrNull()
                check(index?.getString("status") != "FAILED") { "Vector index failed: $index" }
                index?.takeIf { it.getBoolean("queryable", false) }
            }
        }
    }

    // Atlas Search indexes build and ingest asynchronously.
    private suspend fun <T : Any> eventually(check: suspend () -> T?): T =
        withTimeout(90_000) {
            var result = check()
            while (result == null) {
                delay(250)
                result = check()
            }
            result
        }

    private suspend fun withStores(
        vararg stores: StorageNameSpace,
        test: suspend () -> Unit,
    ) {
        try {
            stores.forEach { it.initialize() }
            test()
        } finally {
            stores.reversed().forEach { it.finalize() }
        }
    }

    companion object {
        private val mongo = MongoDBAtlasLocalContainer("mongodb/mongodb-atlas-local:8.0.12")

        @BeforeClass
        @JvmStatic
        fun startMongo() {
            mongo.start()
        }

        @AfterClass
        @JvmStatic
        fun stopMongo() {
            mongo.stop()
        }
    }
}
