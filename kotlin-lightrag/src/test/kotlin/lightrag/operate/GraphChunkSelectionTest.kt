package lightrag.operate

import dev.langchain4j.data.embedding.Embedding
import dev.langchain4j.data.segment.TextSegment
import dev.langchain4j.model.output.Response
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import kotlinx.coroutines.runBlocking
import lightrag.TestEmbeddings
import lightrag.core.Constants
import lightrag.core.QueryParam
import lightrag.core.QueryResult
import lightrag.core.types.BaseKVStorage
import lightrag.core.types.BaseVectorStorage
import lightrag.kg.memory.InMemoryGraphStorage
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class GraphChunkSelectionTest {
    @Test
    fun `global query resolves reversed edge hits and ranks only graph evidence against the original question`() =
        runBlocking {
            val embedding = TestEmbeddings.mockEmbeddingModel(mapOf("original question" to listOf(1f, 0f)))
            every { embedding.embedAll(any<List<TextSegment>>()) } answers {
                assertEquals(listOf("original question", "theme"), firstArg<List<TextSegment>>().map { it.text() })
                Response.from(listOf(Embedding.from(floatArrayOf(1f, 0f)), Embedding.from(floatArrayOf(0f, 1f))))
            }
            val graph = InMemoryGraphStorage("search", "test", embeddingFunc = embedding)
            graph.upsertNode("A", mapOf("source_id" to "weak${Constants.GRAPH_FIELD_SEP}strong", "entity_type" to "concept"))
            graph.upsertNode("B", emptyMap())
            graph.upsertEdge("A", "B", mapOf("description" to "A connects to B", "source_id" to "strong"))
            val edges = mockk<BaseVectorStorage>(relaxed = true)
            coEvery { edges.query("theme", any(), listOf(0f, 1f)) } returns listOf(mapOf("src_id" to "B", "tgt_id" to "A"))
            val chunks = mockk<BaseKVStorage>()
            coEvery { chunks.getById("strong") } returns mapOf("content" to "Relevant graph evidence")
            val vectors = mockk<BaseVectorStorage>()
            every { vectors.embeddingFunc } returns embedding
            coEvery { vectors.getVectorsByIds(listOf("weak", "strong")) } returns
                mapOf("weak" to listOf(0f, 1f), "strong" to listOf(1f, 0f))
            val processor =
                QueryProcessor(
                    graph,
                    mockk(),
                    edges,
                    chunks,
                    mockk(),
                    null,
                    mapOf(
                        "related_chunk_number" to 2,
                        "embedding_func" to embedding,
                    ),
                )
            val result =
                assertNotNull(
                    processor.kgQuery(
                        "original question",
                        QueryParam(mode = "global", hlKeywords = listOf("theme"), onlyNeedContext = true),
                        chunksVdb = vectors,
                    ),
                )
            assertEquals(listOf("strong"), chunkIds(result))
            assertTrue(result.content.orEmpty().contains("A connects to B"))
            assertTrue(result.content.orEmpty().contains("\"type\":\"concept\""))
            coVerify(exactly = 0) { vectors.query(any(), any(), any()) }
            coVerify(exactly = 1) { vectors.getVectorsByIds(any()) }
            verify(exactly = 0) { embedding.embed(any<String>()) }
        }

    @Test
    fun `weighted selection counts repeated evidence and redistributes unused quotas`() {
        val sep = Constants.GRAPH_FIELD_SEP
        val records =
            listOf("low${sep}shared", "shared${sep}next${sep}extra${sep}last", "last", "manual_creation")
                .map { mapOf("source_id" to it) }
        val groups = graphChunkGroups(records, setOf("next"))
        assertEquals(listOf(listOf("shared", "low"), listOf("last", "extra")), groups)
        assertEquals(listOf("shared", "low", "last", "extra"), selectByWeight(groups, 3))
        assertEquals(emptyList(), selectByWeight(groups, 0))
    }

    @Test
    fun `missing vector falls back to weighted graph evidence without misattributing a missing chunk`() =
        runBlocking {
            val graph = InMemoryGraphStorage("search", "test", embeddingFunc = mockk())
            graph.upsertNode("A", mapOf("source_id" to "missing${Constants.GRAPH_FIELD_SEP}saved"))
            val entities = mockk<BaseVectorStorage>(relaxed = true)
            coEvery { entities.query("A", any(), any()) } returns listOf(mapOf("entity_name" to "A"))
            val chunks = mockk<BaseKVStorage>()
            coEvery { chunks.getById("missing") } returns null
            coEvery { chunks.getById("saved") } returns mapOf("content" to "Saved text")
            val vectors = mockk<BaseVectorStorage>()
            coEvery { vectors.getVectorsByIds(any()) } returns mapOf("saved" to listOf(1f))
            val param = QueryParam(mode = "local", llKeywords = listOf("A"), onlyNeedContext = true)
            val processor = QueryProcessor(graph, entities, mockk(), chunks, mockk(), null, emptyMap())
            val result = assertNotNull(processor.kgQuery("question", param, chunksVdb = vectors))
            assertEquals(listOf("saved"), chunkIds(result))

            val disabled = QueryProcessor(graph, entities, mockk(), chunks, mockk(), null, mapOf("related_chunk_number" to 0))
            assertEquals(emptyList(), chunkIds(assertNotNull(disabled.kgQuery("question", param, chunksVdb = vectors))))
            coVerify(exactly = 1) { vectors.getVectorsByIds(any()) }
        }

    private fun chunkIds(result: QueryResult): List<Any?> {
        val data = result.rawData?.get("data") as Map<*, *>
        return (data["chunks"] as List<*>).map { (it as Map<*, *>)["chunk_id"] }
    }
}
