package lightrag.services

import kotlinx.coroutines.runBlocking
import lightrag.TestEmbeddings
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
    fun `workspace isolates persisted document and cache namespaces`() = runBlocking {
        val embedding = TestEmbeddings.mockEmbeddingModel()
        fun manager(workspace: String) = StorageManager(
            directory.root.path, embedding, globalConfig = emptyMap(), workspace = workspace, enableLlmCache = true,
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
        val manager = StorageManager(
            directory.root.path, embedding, globalConfig = emptyMap(), workspace = "alpha",
            kvStorageName = "Neo4jKVStorage", docStatusStorageName = "Neo4jDocStatusStorage", enableLlmCache = true,
        )
        assertIs<Neo4jKVStorage>(manager.fullDocs)
        assertIs<Neo4jKVStorage>(manager.llmCache)
        assertIs<Neo4jDocStatusStorage>(manager.docStatusStorage)
        assertFailsWith<IllegalArgumentException> {
            StorageManager(directory.root.path, embedding, graphStorageName = "typo", globalConfig = emptyMap())
        }
    }
}
