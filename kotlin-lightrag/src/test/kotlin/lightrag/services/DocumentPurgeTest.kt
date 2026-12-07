package lightrag.services

import dev.langchain4j.data.embedding.Embedding
import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.output.Response
import io.mockk.coEvery
import io.mockk.every
import io.mockk.mockk
import io.mockk.spyk
import io.mockk.verify
import kotlinx.coroutines.runBlocking
import lightrag.TestEmbeddings
import lightrag.core.Constants
import lightrag.kg.json.JsonKVStorage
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
            val firstChunk = "$firstId-chunk-000"
            val secondChunk = "$secondId-chunk-000"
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
                    .getById("rel-${computeMd5("AB")}")
                    ?.get("content")
                    .toString()
                    .endsWith("second"),
            )

            assertEquals("success", manager.purgeDocument(secondId)["status"])
            assertNull(graph.getEdge("A", "B"))
            assertNull(graph.getNode("A"))
            assertNull(manager.relationshipsVdb.getById("rel-${computeMd5("AB")}"))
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
                    mapOf("entity_id" to "A", "description" to "manual contribution", "manual_contribution" to "true"),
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
                assertNotNull(manager.textChunks.getById("$id-chunk-000"))
            } finally {
                manager.close(persistSnapshots = false)
            }
        }

    @Test
    fun `both anchors commit before graph writes and retry reuses the persisted extraction`() =
        runBlocking {
            val root = directory.newFolder()
            val model = mockk<ChatModel>()
            every { model.chat(any<ChatRequest>()) } returns extraction("evidence")
            val embedding = TestEmbeddings.mockEmbeddingModel()
            val config = mapOf("llm_model_func" to model, "entity_extract_max_gleaning" to 0)
            val relations = spyk(JsonKVStorage("full_relations", "default", mapOf("working_dir" to root.path), embedding))
            val manager = StorageManager(root.path, embedding, fullRelationsStorageOverride = relations, globalConfig = config)
            manager.initialize()
            val service = IngestionService(manager, config, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
            val id = computeMd5("document")
            coEvery { relations.indexDoneCallback() } throws IllegalStateException("anchor unavailable")

            assertFailsWith<IllegalStateException> { service.insert("document") }
            assertNull(manager.graphStorage.getNode("A"))
            assertEquals(
                false,
                manager.fullDocs
                    .getById(id)
                    ?.manifest()
                    ?.graphMutationStarted,
            )
            assertEquals(listOf("A", "B"), manager.fullEntities.getById(id)?.get("entity_names"))

            coEvery { relations.indexDoneCallback() } coAnswers { callOriginal() }
            assertEquals(setOf(id), service.retryFailedDocuments(setOf(id)))
            assertEquals(
                true,
                manager.fullDocs
                    .getById(id)
                    ?.manifest()
                    ?.graphMutationStarted,
            )
            assertEquals(listOf(listOf("A", "B")), manager.fullRelations.getById(id)?.get("relation_pairs"))
            assertNotNull(manager.graphStorage.getEdge("A", "B"))
            verify(exactly = 1) { model.chat(any<ChatRequest>()) }
        }

    @Test
    fun `KEEP saves hidden evidence and purge restores it to the graph projection`() =
        runBlocking {
            val root = directory.newFolder()
            val model = mockk<ChatModel>()
            every { model.chat(any<ChatRequest>()) } returnsMany listOf(extraction("first"), extraction("second"))
            val config =
                mapOf(
                    "llm_model_func" to model,
                    "entity_extract_max_gleaning" to 0,
                    "max_source_ids_per_entity" to 1,
                    "max_source_ids_per_relation" to 1,
                )
            val manager = StorageManager(root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = config)
            manager.initialize()
            val service = IngestionService(manager, config, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
            service.insert("first")
            service.insert("second")
            val firstId = computeMd5("first")
            val secondId = computeMd5("second")
            val firstChunk = "$firstId-chunk-000"
            val secondChunk = "$secondId-chunk-000"
            assertEquals(listOf(firstChunk, secondChunk), manager.entityChunks.getById("A")?.get("chunk_ids"))
            assertEquals(listOf(firstChunk, secondChunk), manager.relationChunks.getById("A#B")?.get("chunk_ids"))
            val edge = assertNotNull(manager.graphStorage.getEdge("A", "B"))
            assertEquals("first", edge["description"])
            assertEquals(firstChunk, edge["source_id"])
            assertEquals("1.0", edge["weight"])

            assertEquals("success", service.deleteByDocId(firstId)["status"])
            assertNull(manager.fullEntities.getById(firstId))
            assertNull(manager.fullRelations.getById(firstId))
            assertEquals(listOf(secondChunk), manager.relationChunks.getById("A#B")?.get("chunk_ids"))
            assertEquals("second", manager.graphStorage.getEdge("A", "B")?.get("description"))
            assertEquals(secondChunk, manager.graphStorage.getNode("A")?.get("source_id"))
        }

    @Test
    fun `FIFO accumulates on ingestion and rebuilds the capped surviving projection on purge`() =
        runBlocking {
            val model = mockk<ChatModel>()
            every { model.chat(any<ChatRequest>()) } returnsMany listOf(extraction("first"), extraction("second"), extraction("third"))
            val config =
                mapOf(
                    "llm_model_func" to model,
                    "entity_extract_max_gleaning" to 0,
                    "source_ids_limit_method" to "FIFO",
                    "max_source_ids_per_relation" to 1,
                )
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = config)
            manager.initialize()
            val service = IngestionService(manager, config, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
            service.insert("first")
            service.insert("second")
            service.insert("third")
            val firstChunk = "${computeMd5("first")}-chunk-000"
            val secondChunk = "${computeMd5("second")}-chunk-000"
            val thirdChunk = "${computeMd5("third")}-chunk-000"

            val edge = assertNotNull(manager.graphStorage.getEdge("A", "B"))
            assertEquals(listOf("first", "second", "third").joinToString(Constants.GRAPH_FIELD_SEP), edge["description"])
            assertEquals(thirdChunk, edge["source_id"])
            assertEquals("3.0", edge["weight"])
            assertEquals(listOf(firstChunk, secondChunk, thirdChunk), manager.relationChunks.getById("A#B")?.get("chunk_ids"))

            assertEquals("success", service.deleteByDocId(computeMd5("third"))["status"])
            assertEquals(listOf(firstChunk, secondChunk), manager.relationChunks.getById("A#B")?.get("chunk_ids"))
            assertEquals("second", manager.graphStorage.getEdge("A", "B")?.get("description"))
            assertEquals("1.0", manager.graphStorage.getEdge("A", "B")?.get("weight"))
        }

    @Test
    fun `zero source limits rebuild descriptions from a surviving contribution`() =
        runBlocking {
            val model = mockk<ChatModel>()
            every { model.chat(any<ChatRequest>()) } returnsMany listOf(extraction("first"), extraction("second"))
            val config =
                mapOf(
                    "llm_model_func" to model,
                    "entity_extract_max_gleaning" to 0,
                    "source_ids_limit_method" to "FIFO",
                    "max_source_ids_per_entity" to 0,
                    "max_source_ids_per_relation" to 0,
                )
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = config)
            manager.initialize()
            val service = IngestionService(manager, config, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
            service.insert("first")
            service.insert("second")
            assertEquals("success", service.deleteByDocId(computeMd5("first"))["status"])
            val node = assertNotNull(manager.graphStorage.getNode("A"))
            val edge = assertNotNull(manager.graphStorage.getEdge("A", "B"))
            assertEquals("second", node["description"])
            assertEquals("second", edge["description"])
            assertEquals("", node["source_id"])
            assertEquals("", edge["source_id"])
        }

    @Test
    fun `zero entity source cap prefers surviving explicit evidence over an earlier endpoint`() =
        runBlocking {
            val model = mockk<ChatModel>()
            val endpoint =
                ChatResponse
                    .builder()
                    .aiMessage(
                        AiMessage(
                            """{"entities":[],"relations":[{"source":"A","target":"B","keywords":"link","description":"endpoint"}]}""",
                        ),
                    ).build()
            every { model.chat(any<ChatRequest>()) } returnsMany listOf(extraction("removed"), endpoint, extraction("explicit"))
            val config =
                mapOf("llm_model_func" to model, "entity_extract_max_gleaning" to 0, "max_source_ids_per_entity" to 0)
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = config)
            manager.initialize()
            val service = IngestionService(manager, config, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
            service.insert("removed")
            service.insert("earlier endpoint")
            service.insert("explicit")
            assertEquals("success", service.deleteByDocId(computeMd5("removed"))["status"])
            val node = assertNotNull(manager.graphStorage.getNode("A"))
            assertEquals("explicit", node["description"])
            assertEquals("", node["source_id"])
        }

    @Test
    fun `relation-only purge removes untouched placeholders and preserves manual edits`() =
        runBlocking {
            val model = mockk<ChatModel>()
            every { model.chat(any<ChatRequest>()) } returns
                ChatResponse
                    .builder()
                    .aiMessage(
                        AiMessage(
                            """
                            {"entities":[],"relations":[{"source":"A","target":"B","keywords":"link","description":"evidence"}]}
                            """.trimIndent(),
                        ),
                    ).build()
            val config = mapOf("llm_model_func" to model, "entity_extract_max_gleaning" to 0, "max_source_ids_per_relation" to 1)
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = config)
            manager.initialize()
            val service = IngestionService(manager, config, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
            service.insert("first")
            service.insert("second")
            assertEquals("success", service.deleteByDocId(computeMd5("first"))["status"])
            assertEquals("true", manager.graphStorage.getNode("A")?.get("purge_placeholder"))
            manager.graphStorage.upsertNode("A", mapOf("description" to "manual", "manual_contribution" to "true"))
            assertEquals("success", service.deleteByDocId(computeMd5("second"))["status"])
            assertEquals("manual", manager.graphStorage.getNode("A")?.get("description"))
            assertNull(manager.graphStorage.getNode("B"))
            assertNull(manager.graphStorage.getEdge("A", "B"))
        }

    @Test
    fun `purge clears persisted description metadata on a retained endpoint`() =
        runBlocking {
            val model = mockk<ChatModel>()
            every { model.chat(any<ChatRequest>()) } returns extraction("private evidence")
            val config = mapOf("llm_model_func" to model, "entity_extract_max_gleaning" to 0)
            val manager = StorageManager(directory.root.path, TestEmbeddings.mockEmbeddingModel(), globalConfig = config)
            manager.initialize()
            val service = IngestionService(manager, config, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
            service.insert("document", "private.txt")
            val graph = manager.graphStorage
            graph.upsertNode("Manual", mapOf("description" to "standalone"))
            graph.upsertEdge("A", "Manual", mapOf("description" to "manual relation", "manual_contribution" to "true"))

            assertEquals("success", service.deleteByDocId(computeMd5("document"))["status"])
            val endpoint = assertNotNull(graph.getNode("A"))
            assertEquals("", endpoint["description"])
            assertEquals("", endpoint["file_path"])
            assertEquals("[]", endpoint["description_fragments"])
            assertEquals("", endpoint["description_digest"])
            assertTrue(graph.hasEdge("A", "Manual"))
        }

    @Test
    fun `retry failure reports documents that completed and keeps the original cause`() =
        runBlocking {
            val model = mockk<ChatModel>()
            every { model.chat(any<ChatRequest>()) } returns extraction("evidence")
            val embedding = TestEmbeddings.mockEmbeddingModel()
            val config = mapOf("llm_model_func" to model, "entity_extract_max_gleaning" to 0)
            val manager = StorageManager(directory.root.path, embedding, globalConfig = config)
            manager.initialize()
            val service = IngestionService(manager, config, { it.map(Char::code) }, { it.map(Int::toChar).joinToString("") })
            service.insert("first document")
            service.insert("second document")
            val first = computeMd5("first document")
            val second = computeMd5("second document")
            manager.docStatusStorage.upsert(
                listOf(first, second).associateWith { mapOf("status" to "failed") },
            )
            val problem = IllegalStateException("embedding unavailable")
            every { embedding.embed("second document") } throws problem

            val failure = assertFailsWith<DocumentRetryException> { service.retryFailedDocuments(setOf(first, second)) }
            assertEquals(problem, failure.cause)
            assertEquals(mapOf(first to "processed", second to "failed"), failure.statuses)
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
