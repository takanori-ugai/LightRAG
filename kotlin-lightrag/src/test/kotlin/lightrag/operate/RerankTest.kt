package lightrag.operate

import kotlinx.coroutines.runBlocking
import lightrag.core.QueryParam
import org.junit.Test
import kotlin.test.assertEquals

class RerankTest {
    @Test
    fun `ranks before applying the chunk limit and minimum score`() =
        runBlocking {
            val chunks = listOf(mapOf("content" to "first"), mapOf("content" to "relevant"), mapOf("content" to "third"))
            val config =
                mapOf(
                    "min_rerank_score" to 0.5,
                    "rerank_func" to
                        ChunkReranker { query, texts ->
                            assertEquals("query", query)
                            assertEquals(listOf("first", "relevant", "third"), texts)
                            listOf(RerankScore(0, 0.3), RerankScore(1, 0.9), RerankScore(2, 0.1))
                        },
                )
            assertEquals(listOf(chunks[1] + ("rerank_score" to 0.9)), rerankChunks("query", chunks, QueryParam(chunkTopK = 2), config))
            assertEquals(chunks.take(2), rerankChunks("query", chunks, QueryParam(chunkTopK = 2, enableRerank = false), config))
        }

    @Test
    fun `invalid provider index preserves retrieval order`() =
        runBlocking {
            val chunks = listOf(mapOf("content" to "first"))
            val config = mapOf("rerank_func" to ChunkReranker { _, _ -> listOf(RerankScore(10, 0.9)) })
            assertEquals(chunks, rerankChunks("query", chunks, QueryParam(), config))
        }

    @Test
    fun `empty response retains retrieval order and mixed responses keep usable scores`() =
        runBlocking {
            val chunks = listOf(mapOf("text" to "one"), mapOf("document" to "two"), mapOf("chunk_content" to "three"))
            val param = QueryParam(chunkTopK = 0, topK = 1)
            val empty = mapOf("rerank_model_func" to ChunkReranker { _, _ -> emptyList() })
            assertEquals(chunks, rerankChunks("query", chunks, param, empty))

            val mixed =
                mapOf(
                    "rerank_model_func" to
                        ChunkReranker { _, documents ->
                            assertEquals(listOf("one", "two", "three"), documents)
                            listOf(RerankScore(-1, 1.0), RerankScore(2, 0.8), RerankScore(0, Double.NaN), RerankScore(1, 0.9))
                        },
                )
            assertEquals(
                listOf(chunks[2] + ("rerank_score" to 0.8), chunks[1] + ("rerank_score" to 0.9)),
                rerankChunks("query", chunks, param, mixed),
            )
            val excluded = mixed + ("min_rerank_score" to 0.95)
            assertEquals(emptyList(), rerankChunks("query", chunks, param, excluded))
        }
}
