package lightrag.services

import dev.langchain4j.data.embedding.Embedding
import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.output.Response
import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.runBlocking
import lightrag.TestEmbeddings
import lightrag.core.Constants
import lightrag.utils.computeMd5
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class DocumentPurgeTest {
    @get:Rule
    val directory = TemporaryFolder()

    @Test
    fun `removes a document and rebuilds shared graph records from persisted contributions`() =
        runBlocking {
            val model = mockk<ChatModel>(relaxed = true)
            every { model.chat(any<ChatRequest>()) } returnsMany listOf(extraction("first"), extraction("second"))
            val root = directory.newFolder()
            val config = mapOf("llm_model_func" to model, "working_dir" to root.path, "entity_extract_max_gleaning" to 0)
            val embedding = TestEmbeddings.mockEmbeddingModel(default = listOf(1.0f, 0.0f))

            fun storage() = StorageManager(root.path, embedding, globalConfig = config)
            val initial = storage()
            initial.initialize()
            val service = IngestionService(initial, config, { it.map(Char::code) }, { values -> values.map(Int::toChar).joinToString("") })
            service.insert("first document", "first.txt")
            service.insert("second document", "second.txt")

            val manager = storage()
            manager.initialize()
            val graph = manager.chunkEntityRelationGraph
            val firstId = computeMd5("first document")
            val secondId = computeMd5("second document")
            val firstChunk = computeMd5("$firstId:0:first document")
            val secondChunk = computeMd5("$secondId:0:second document")
            val edge = assertNotNull(graph.getEdge("A", "B"))
            assertEquals("first${Constants.GRAPH_FIELD_SEP}second", edge["description"])

            every { embedding.embed("A\nsecond") } throws IllegalStateException("embedding unavailable")
            assertFailsWith<IllegalStateException> { manager.purgeDocument(firstId) }
            assertNotNull(manager.fullDocs.getById(firstId))
            assertNotNull(manager.textChunks.getById(firstChunk))
            every { embedding.embed("A\nsecond") } returns Response.from(Embedding(floatArrayOf(1.0f, 0.0f)))

            assertEquals("success", manager.purgeDocument(firstId)["status"])
            assertNull(manager.fullDocs.getById(firstId))
            assertNull(manager.docStatusStorage.getById(firstId))
            assertNull(manager.textChunks.getById(firstChunk))
            assertNull(manager.chunksVdb.getById(firstChunk))
            assertNotNull(manager.textChunks.getById(secondChunk))
            assertEquals("second", graph.getEdge("A", "B")?.get("description"))
            assertEquals("second", graph.getNode("A")?.get("description"))
            assertEquals("1.0", graph.getEdge("A", "B")?.get("weight"))
            assertTrue(
                manager.relationshipsVdb
                    .getById(computeMd5("A#B"))
                    ?.get("content")
                    .toString()
                    .endsWith("second"),
            )

            assertEquals("success", manager.purgeDocument(secondId)["status"])
            assertNull(graph.getEdge("A", "B"))
            assertNull(graph.getNode("A"))
            assertNull(manager.relationshipsVdb.getById(computeMd5("A#B")))
            assertEquals("not_found", manager.purgeDocument(secondId)["status"])
        }

    @Test
    fun `refuses deletion of a legacy document with no contribution manifest`() =
        runBlocking {
            val manager =
                StorageManager(
                    directory.root.path,
                    TestEmbeddings.mockEmbeddingModel(default = listOf(1.0f, 0.0f)),
                    globalConfig = emptyMap(),
                )
            manager.initialize()
            manager.fullDocs.upsert(mapOf("legacy" to mapOf("content" to "legacy text")))
            manager.textChunks.upsert(mapOf("chunk" to mapOf("content" to "legacy text", "full_doc_id" to "legacy")))
            assertEquals("conflict", manager.purgeDocument("legacy")["status"])
            assertNotNull(manager.fullDocs.getById("legacy"))
            assertNotNull(manager.textChunks.getById("chunk"))
            Unit
        }

    @Test
    fun `purge refuses to erase a merged manual contribution`() =
        runBlocking<Unit> {
            val model = mockk<ChatModel>()
            every { model.chat(any<ChatRequest>()) } returns extraction("document contribution")
            val config = mapOf("llm_model_func" to model, "entity_extract_max_gleaning" to 0)
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = config)
            manager.initialize()
            try {
                manager.graphStorage.upsertNode(
                    "A",
                    mapOf("entity_id" to "A", "description" to "manual contribution", "source_id" to "manual_creation"),
                )
                val service = IngestionService(manager, config, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
                service.insert("document")
                val id = computeMd5("document")
                assertEquals("conflict", service.deleteByDocId(id)["status"])
                assertTrue(
                    manager.graphStorage
                        .getNode("A")
                        ?.get("description")
                        .orEmpty()
                        .contains("manual contribution"),
                )
                assertNotNull(manager.fullDocs.getById(id))
            } finally {
                manager.close(persistSnapshots = false)
            }
        }

    @Test
    fun `automatic recovery validates saved chunk layout and preserves manual graph records`() =
        runBlocking<Unit> {
            val model = mockk<ChatModel>()
            every { model.chat(any<ChatRequest>()) } returns extraction("saved evidence")
            val config = mapOf("llm_model_func" to model, "entity_extract_max_gleaning" to 0)
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = config)
            manager.initialize()
            try {
                fun service(options: Map<String, Any?>) =
                    IngestionService(manager, options, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
                service(config).insert("document evidence")
                manager.graphStorage.upsertNode("Manual", mapOf("description" to "keep me"))
                manager.textChunks.drop()

                assertFailsWith<IllegalStateException> {
                    service(config + mapOf("chunk_token_size" to 5, "chunk_overlap_token_size" to 0)).rebuildDerivedStorageIfEmpty()
                }
                assertTrue(manager.graphStorage.hasNode("A"))
                assertTrue(manager.graphStorage.hasNode("Manual"))
                service(config).rebuildDerivedStorageIfEmpty()
                assertEquals("keep me", manager.graphStorage.getNode("Manual")?.get("description"))
                val id = computeMd5("document evidence")
                assertNotNull(manager.textChunks.getById(computeMd5("$id:0:document evidence")))
            } finally {
                manager.close(persistSnapshots = false)
            }
        }

    private fun extraction(description: String): ChatResponse =
        ChatResponse
            .builder()
            .aiMessage(
                AiMessage(
                    """
                    {"entities":[{"name":"A","type":"Concept","description":"$description"},
                                 {"name":"B","type":"Concept","description":"$description"}],
                     "relations":[{"source":"A","target":"B","keywords":"link","description":"$description"}]}
                    """.trimIndent(),
                ),
            ).build()
}
