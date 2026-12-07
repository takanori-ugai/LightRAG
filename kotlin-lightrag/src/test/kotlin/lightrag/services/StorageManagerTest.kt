package lightrag.services

import kotlinx.coroutines.runBlocking
import lightrag.TestEmbeddings
import lightrag.kg.mongo.MongoDocStatusStorage
import lightrag.kg.mongo.MongoGraphStorage
import lightrag.kg.mongo.MongoKVStorage
import lightrag.kg.mongo.MongoVectorDBStorage
import lightrag.kg.neo4j.Neo4jDocStatusStorage
import lightrag.kg.neo4j.Neo4jKVStorage
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull

class StorageManagerTest {
    @get:Rule
    val directory = TemporaryFolder()

    @Test
    fun `explicit reset clears corrupt snapshots before loading them`() =
        runBlocking {
            val path = directory.newFile("kv_store_full_docs.json")
            path.writeText("not a JSON snapshot")
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = emptyMap())
            assertFailsWith<Exception> { manager.initialize() }
            manager.initialize(resetStorage = true)
            manager.drop()
            assertEquals(false, path.exists())
            manager.close(persistSnapshots = false)
        }

    @Test
    fun `selects MongoDB for all four storage families`() {
        val manager =
            StorageManager(
                directory.root.path,
                TestEmbeddings.mockEmbeddingModel(),
                globalConfig = emptyMap(),
                workspace = "alpha",
                graphStorageName = "MongoGraphStorage",
                vectorStorageName = "MongoVectorDBStorage",
                kvStorageName = "MongoKVStorage",
                docStatusStorageName = "MongoDocStatusStorage",
                enableLlmCache = true,
            )

        assertIs<MongoKVStorage>(manager.fullDocs)
        assertIs<MongoKVStorage>(manager.llmCache)
        assertIs<MongoDocStatusStorage>(manager.docStatusStorage)
        assertIs<MongoGraphStorage>(manager.graphStorage)
        assertIs<MongoVectorDBStorage>(manager.chunksVdb)
        assertIs<MongoVectorDBStorage>(manager.entitiesVdb)
        assertIs<MongoVectorDBStorage>(manager.relationshipsVdb)
        assertEquals("alpha", manager.chunksVdb.workspace)
    }

    @Test
    fun `legacy default storage identity is distinct from an explicit default workspace`() {
        val embedding = TestEmbeddings.mockEmbeddingModel()

        fun manager(workspace: String) =
            StorageManager(
                directory.root.path,
                embedding,
                globalConfig = emptyMap(),
                workspace = workspace,
                kvStorageName = "Neo4jKVStorage",
                docStatusStorageName = "Neo4jDocStatusStorage",
            )

        val legacy = manager("")
        val explicit = manager("default")
        assertEquals("default", legacy.fullDocs.workspace)
        kotlin.test.assertNotEquals(legacy.fullDocs.workspace, explicit.fullDocs.workspace)
        kotlin.test.assertNotEquals(legacy.docStatusStorage.workspace, explicit.docStatusStorage.workspace)
        kotlin.test.assertNotEquals(legacy.chunksVdb.workspace, explicit.chunksVdb.workspace)
        assertFailsWith<IllegalArgumentException> { manager("default_") }
    }

    @Test
    fun `workspace isolates persisted document and cache namespaces`() =
        runBlocking {
            val embedding = TestEmbeddings.mockEmbeddingModel()

            fun manager(workspace: String) =
                StorageManager(
                    directory.root.path,
                    embedding,
                    globalConfig = emptyMap(),
                    workspace = workspace,
                    enableLlmCache = true,
                )
            val alpha = manager("alpha")
            alpha.initialize()
            alpha.fullDocs.upsert(mapOf("id" to mapOf("content" to "alpha document")))
            assertNotNull(alpha.llmCache).upsert(mapOf("id" to mapOf("content" to "alpha answer")))
            alpha.persist()
            val beta = manager("beta")
            beta.initialize()
            assertNull(beta.fullDocs.getById("id"))
            assertNull(beta.llmCache?.getById("id"))
            val reloaded = manager("alpha")
            reloaded.initialize()
            assertEquals("alpha document", reloaded.fullDocs.getById("id")?.get("content"))
            assertEquals("alpha answer", reloaded.llmCache?.getById("id")?.get("content"))
        }

    @Test
    fun `selects installed KV and status backends independently and rejects unknown names`() {
        val embedding = TestEmbeddings.mockEmbeddingModel()
        val manager =
            StorageManager(
                directory.root.path,
                embedding,
                globalConfig = emptyMap(),
                workspace = "alpha",
                kvStorageName = "Neo4jKVStorage",
                docStatusStorageName = "Neo4jDocStatusStorage",
                enableLlmCache = true,
            )
        assertIs<Neo4jKVStorage>(manager.fullDocs)
        assertIs<Neo4jKVStorage>(manager.llmCache)
        assertIs<Neo4jDocStatusStorage>(manager.docStatusStorage)
        assertFailsWith<IllegalArgumentException> {
            StorageManager(directory.root.path, embedding, graphStorageName = "typo", globalConfig = emptyMap())
        }
    }
}
