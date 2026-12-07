package lightrag.kg.neo4j

import kotlinx.coroutines.runBlocking
import lightrag.TestEmbeddings
import lightrag.core.Neo4jConfig
import lightrag.core.types.BaseVectorStorage
import lightrag.core.types.DocStatus
import lightrag.core.types.StorageNameSpace
import org.junit.AfterClass
import org.junit.BeforeClass
import org.junit.Test
import org.neo4j.driver.AuthTokens
import org.neo4j.driver.GraphDatabase
import org.testcontainers.neo4j.Neo4jContainer
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class Neo4jStorageIntegrationTest {
    private val config
        get() =
            mapOf(
                "neo4j" to Neo4jConfig(neo4j.boltUrl, "neo4j", neo4j.adminPassword, "neo4j"),
                "embedding_dimension" to 2,
            )
    private val embedding = TestEmbeddings.mockEmbeddingModel(mapOf("near" to listOf(1f, 0f), "far" to listOf(0f, 1f)))

    @Test
    fun `persistent KV and status stores reject missing connection configuration`() =
        runBlocking {
            assertFailsWith<IllegalStateException> {
                Neo4jKVStorage("full_docs", "unconfigured", emptyMap(), embedding).initialize()
            }
            assertFailsWith<IllegalStateException> {
                Neo4jDocStatusStorage("doc_status", "unconfigured", emptyMap(), embedding).initialize()
            }
            Unit
        }

    @Test
    fun `KV data survives reopening and workspaces isolate identical keys`() =
        runBlocking {
            val writer = Neo4jKVStorage("full_docs", "alpha", config, embedding)
            val reader = Neo4jKVStorage("full_docs", "alpha", config, embedding)
            val isolated = Neo4jKVStorage("full_docs", "beta", config, embedding)
            withStorage(writer) {
                writer.upsert(mapOf("doc" to mapOf("content" to "persisted")))
            }
            withStorage(isolated) {
                assertNull(isolated.getById("doc"))
                isolated.upsert(mapOf("doc" to mapOf("content" to "isolated")))
            }
            withStorage(reader) {
                assertEquals("persisted", reader.getById("doc")?.get("content"))
                assertEquals(setOf("missing"), reader.filterKeys(setOf("doc", "missing")))
                reader.delete(listOf("doc"))
                assertTrue(reader.isEmpty())
            }
            withStorage(Neo4jKVStorage("full_docs", "beta", config, embedding)) {
                assertEquals("isolated", it.getById("doc")?.get("content"))
            }
            withStorage(Neo4jKVStorage("full_docs", "alpha", config, embedding)) {
                assertNull(it.getById("doc"))
            }
        }

    @Test
    fun `document status persists partial updates and supports tracking and pagination`() =
        runBlocking {
            withStorage(Neo4jDocStatusStorage("doc_status", "status", config, embedding)) {
                it.upsert(
                    mapOf(
                        "a" to mapOf("file_path" to "first.txt", "track_id" to "batch", "updated_at" to "2026-01-01"),
                        "b" to mapOf("track_id" to "batch", "updated_at" to "2026-01-02"),
                    ),
                )
                it.upsert(mapOf("a" to mapOf("status" to DocStatus.PROCESSED.value)))
            }
            withStorage(Neo4jDocStatusStorage("doc_status", "status", config, embedding)) {
                assertEquals("first.txt", it.getDocsByStatus(DocStatus.PROCESSED)["a"]?.filePath)
                assertEquals(setOf("a", "b"), it.getDocsByTrackId("batch").keys)
                assertEquals(mapOf("pending" to 1, "processed" to 1), it.getStatusCounts())
                assertEquals("a", it.getDocByFilePath("first.txt")?.get("id"))
                val (page, total) = it.getDocsPaginated(page = 2, pageSize = 1)
                assertEquals(2, total)
                assertEquals("a", page.single().first)
            }
        }

    @Test
    fun `graph persists nodes and edges and detaches incident edges on deletion`() =
        runBlocking {
            withStorage(Neo4jGraphStorage("chunk_entity_relation_graph", config, embedding, "graph")) {
                it.upsertNode("a", mapOf("entity_id" to "a", "description" to "first"))
                it.upsertNode("b", mapOf("entity_id" to "b", "description" to "second"))
                it.upsertEdge("a", "b", mapOf("description" to "related", "weight" to "1"))
            }
            withStorage(Neo4jGraphStorage("chunk_entity_relation_graph", config, embedding, "graph")) {
                assertEquals("first", it.getNode("a")?.get("description"))
                assertTrue(it.hasEdge("b", "a"))
                it.deleteNode("a")
                assertFalse(it.hasNode("a"))
                assertFalse(it.hasEdge("a", "b"))
                assertTrue(it.hasNode("b"))
            }
        }

    @Test
    fun `legacy graph migration fences entity types and separates base full text indexes`() =
        runBlocking {
            GraphDatabase.driver(neo4j.boltUrl, AuthTokens.basic("neo4j", neo4j.adminPassword)).use { driver ->
                driver.session().use { session ->
                    session
                        .run(
                            "CREATE (:base:_base {entity_id: 'LegacyAlpha', entity_type: '_base'}), " +
                                "(:_base {entity_id: 'LegacyBeta', entity_type: 'Concept'})",
                        ).consume()
                }
            }
            assertFailsWith<IllegalStateException> {
                withStorage(Neo4jGraphStorage("chunk_entity_relation_graph", config, embedding, "_base")) {}
            }
            // An operator has verified that LegacyAlpha belongs to base.
            GraphDatabase.driver(neo4j.boltUrl, AuthTokens.basic("neo4j", neo4j.adminPassword)).use { driver ->
                driver.session().use { session ->
                    session.run("MATCH (n:base {entity_id: 'LegacyAlpha'}) REMOVE n:_base").consume()
                }
            }
            withStorage(Neo4jGraphStorage("chunk_entity_relation_graph", config, embedding, "base")) { base ->
                withStorage(Neo4jGraphStorage("chunk_entity_relation_graph", config, embedding, "_base")) { explicit ->
                    assertEquals(listOf("LegacyAlpha"), base.searchLabels("Legacy"))
                    assertEquals(listOf("LegacyBeta"), explicit.searchLabels("Legacy"))
                    assertFalse(explicit.hasNode("LegacyAlpha"))
                    assertEquals("success", explicit.drop()["status"])
                    assertTrue(base.hasNode("LegacyAlpha"))
                }
            }
        }

    @Test
    fun `Neo4j vector storage persists vectors and filters results by similarity`() =
        runBlocking {
            verifyVectorStorage { Neo4jVectorStorage("relationships_vdb", "vectors", config, embedding, 0.8) }
        }

    @Test
    fun `Neo4j embedding store searches a native vector index`() =
        runBlocking {
            verifyVectorStorage { Neo4jEmbeddingStoreVectorStorage("relationships_vdb", "native", config, embedding, 0.8) }
        }

    private suspend fun verifyVectorStorage(storage: () -> BaseVectorStorage) {
        withStorage(storage()) {
            it.upsert(
                mapOf(
                    "near" to mapOf("content" to "near", "vector" to listOf(1f, 0f), "src_id" to "a", "tgt_id" to "b"),
                    "far" to mapOf("content" to "far", "vector" to listOf(0f, 1f), "src_id" to "c", "tgt_id" to "d"),
                ),
            )
        }
        withStorage(storage()) {
            assertEquals(listOf(1f, 0f), it.getVectorsByIds(listOf("near"))["near"])
            val near = it.query("query", 2, listOf(1f, 0f)).single()
            assertEquals("near", near["id"])
            assertEquals(1.0, (near["distance"] as Number).toDouble(), 0.001)
            assertEquals("far", it.query("query", 2, listOf(0f, 1f)).single()["id"])
            it.deleteEntityRelation("b")
            assertNull(it.getById("near"))
            assertEquals("c", assertNotNull(it.getById("far"))["src_id"])
        }
    }

    private suspend fun <T : StorageNameSpace> withStorage(
        storage: T,
        test: suspend (T) -> Unit,
    ) {
        try {
            storage.initialize()
            test(storage)
        } finally {
            storage.finalize()
        }
    }

    companion object {
        private val neo4j = Neo4jContainer("neo4j:5.26.12").withRandomPassword()

        @BeforeClass
        @JvmStatic
        fun startNeo4j() {
            neo4j.start()
        }

        @AfterClass
        @JvmStatic
        fun stopNeo4j() {
            neo4j.stop()
        }
    }
}
