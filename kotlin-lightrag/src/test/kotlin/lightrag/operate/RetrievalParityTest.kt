package lightrag.operate

import io.mockk.coEvery
import io.mockk.mockk
import kotlinx.coroutines.runBlocking
import lightrag.core.Constants
import lightrag.core.QueryParam
import lightrag.core.types.BaseKVStorage
import lightrag.core.types.BaseVectorStorage
import lightrag.kg.memory.InMemoryGraphStorage
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class RetrievalParityTest {
    @Test
    fun `mix retains vector chunks and every local relation with stable references`() =
        runBlocking {
            val graph = InMemoryGraphStorage("test", "test", embeddingFunc = mockk())
            graph.upsertNode("A", mapOf("source_id" to "first"))
            graph.upsertNode("B", emptyMap())
            graph.upsertNode("C", emptyMap())
            graph.upsertEdge("A", "B", mapOf("source_id" to "second", "description" to "first relation"))
            graph.upsertEdge("A", "C", mapOf("source_id" to "third", "description" to "second relation"))

            val entities = mockk<BaseVectorStorage>(relaxed = true)
            coEvery { entities.query("A", 1, any()) } returns listOf(mapOf("entity_name" to "A"))
            val chunks = mockk<BaseKVStorage>(relaxed = true)
            coEvery { chunks.getById("first") } returns mapOf("content" to "entity chunk", "file_path" to "graph.txt")
            coEvery { chunks.getById("second") } returns mapOf("content" to "relation chunk one", "file_path" to "graph.txt")
            coEvery { chunks.getById("third") } returns mapOf("content" to "relation chunk two", "file_path" to "graph.txt")
            val vectors = mockk<BaseVectorStorage>(relaxed = true)
            coEvery { vectors.query("query", 4, any()) } returns
                listOf(mapOf("id" to "vector", "content" to "vector chunk", "file_path" to "vector.txt"))

            val processor = QueryProcessor(graph, entities, mockk(), chunks, mockk(), null, emptyMap())
            val result =
                assertNotNull(
                    processor.kgQuery(
                        "query",
                        QueryParam(mode = "mix", llKeywords = listOf("A"), topK = 1, chunkTopK = 4, onlyNeedContext = true),
                        chunksVdb = vectors,
                    ),
                )
            val data = result.rawData?.get("data") as Map<*, *>
            val relationships = data["relationships"] as List<*>
            assertEquals(setOf("B", "C"), relationships.map { (it as Map<*, *>)["tgt_id"] }.toSet())
            assertTrue(result.content.orEmpty().contains("vector chunk"))
            assertEquals(
                listOf(
                    mapOf("reference_id" to "1", "file_path" to "graph.txt"),
                    mapOf("reference_id" to "2", "file_path" to "vector.txt"),
                ),
                result.referenceList,
            )
            val retrieved = (data["chunks"] as List<*>).map { it as Map<*, *> }
            assertEquals(listOf("2", "1", "1", "1"), retrieved.map { it["reference_id"] })
        }

    @Test
    fun `mix counts rendered citations against total token budget`() =
        runBlocking {
            val vectors = mockk<BaseVectorStorage>(relaxed = true)
            coEvery { vectors.query("query", 2, any()) } returns
                listOf(
                    mapOf("id" to "one", "content" to "short evidence", "file_path" to "one.txt"),
                    mapOf("id" to "two", "content" to "x".repeat(4000), "file_path" to "two.txt"),
                )
            val processor =
                QueryProcessor(
                    mockk(),
                    mockk(relaxed = true),
                    mockk(),
                    mockk(relaxed = true),
                    mockk(),
                    null,
                    emptyMap(),
                    tokenizer = { text -> text.map { it.code } },
                )
            val result =
                assertNotNull(
                    processor.kgQuery(
                        "query",
                        QueryParam(mode = "mix", llKeywords = listOf("query"), chunkTopK = 2, maxTotalTokens = 750, onlyNeedPrompt = true),
                        systemPrompt = "{context_data}",
                        chunksVdb = vectors,
                    ),
                )
            assertTrue(result.content.orEmpty().contains("short evidence"))
            assertEquals(listOf("one.txt"), result.referenceList.map { it["file_path"] })
        }

    @Test
    fun `graph merge preserves descriptions and distinct source IDs across inserts and retries`() =
        runBlocking {
            val graph = InMemoryGraphStorage("test", "test", embeddingFunc = mockk())
            val vectors = mockk<BaseVectorStorage>(relaxed = true)
            val result =
                ExtractionResult(
                    entities = listOf(ExtractedEntity("A", "Concept", "entity one")),
                    relations = listOf(ExtractedRelation("B", "A", "first", "relation one")),
                )
            val next =
                ExtractionResult(
                    entities = listOf(ExtractedEntity("A", "Concept", "entity two")),
                    relations = listOf(ExtractedRelation("A", "B", "second", "relation two")),
                )
            for ((extraction, chunk) in listOf(result to "one", next to "two", next to "two")) {
                val (nodes, edges) = processExtractionResult(extraction, chunk)
                mergeNodesAndEdges(nodes, edges, graph, vectors, vectors)
            }
            val separator = Constants.GRAPH_FIELD_SEP
            val node = assertNotNull(graph.getNode("A"))
            val edge = assertNotNull(graph.getEdge("A", "B"))
            assertEquals("one${separator}two", node["source_id"])
            assertEquals("entity one${separator}entity two", node["description"])
            assertEquals("one${separator}two", edge["source_id"])
            assertEquals("relation one${separator}relation two", edge["description"])
            assertEquals(2.0, edge["weight"]?.toDouble())
        }
}
