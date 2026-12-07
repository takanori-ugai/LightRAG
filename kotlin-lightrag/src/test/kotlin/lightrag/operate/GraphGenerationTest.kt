package lightrag.operate

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.model.ModelProvider
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.request.ChatRequestParameters
import dev.langchain4j.model.chat.response.ChatResponse
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import kotlinx.coroutines.runBlocking
import lightrag.core.Constants
import lightrag.core.types.BaseVectorStorage
import lightrag.kg.memory.InMemoryGraphStorage
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class GraphGenerationTest {
    @Test
    fun `relation IDs separate delimiter collisions without renaming ordinary keys`() {
        kotlin.test.assertNotEquals(relationKey("A", "B#C"), relationKey("A#B", "C"))
        kotlin.test.assertEquals(relationKey("A", "B#C"), relationKey("B#C", "A"))
        kotlin.test.assertEquals("A#B", relationKey("B", "A"))
    }

    @Test
    fun `normalizes model names and types before matching endpoints and discards invalid rows`() {
        val (nodes, edges) =
            processExtractionResult(
                ExtractionResult(
                    entities =
                        listOf(
                            ExtractedEntity("“ＡＣＭＥ”", " Business Organization, Other ", "<p>Makes tools</p>"),
                            ExtractedEntity("bad", "constructor", "Invalid type"),
                            ExtractedEntity("empty", "other", " "),
                        ),
                    relations =
                        listOf(
                            ExtractedRelation("ACME", " Device ", "supply，production", "Supplies Device"),
                            ExtractedRelation("ACME", "ＡＣＭＥ", "self", "Self edge"),
                            ExtractedRelation("ACME", "bad", "missing", ""),
                        ),
                ),
                "chunk",
                "source.txt",
            )
        assertEquals(setOf("ACME", "Device"), nodes.keys)
        assertEquals("businessorganization", nodes.getValue("ACME").single().entityType)
        assertEquals("Makes tools", nodes.getValue("ACME").single().description)
        assertEquals("UNKNOWN", nodes.getValue("Device").single().entityType)
        val edge = edges.getValue("ACME#Device").single()
        assertEquals("supply,production", edge.keywords)
        assertEquals("source.txt", edge.filePath)
        assertEquals(1, edges.size)
    }

    @Test
    fun `gleaning preserves history adds missing entities and keeps the more detailed extraction`() =
        runBlocking {
            val chat = mockk<ChatModel>()
            every { chat.defaultRequestParameters() } returns ChatRequestParameters.builder().build()
            every { chat.provider() } returns ModelProvider.OTHER
            every { chat.supportedCapabilities() } returns emptySet()
            every { chat.chat(any<ChatRequest>()) } answers {
                val messages = firstArg<ChatRequest>().messages()
                val response =
                    if (messages.any { it is AiMessage }) {
                        assertTrue(messages.size >= 4)
                        """{"entities":[{"name":"A","type":"concept","description":"A more detailed description"},{"name":"B","type":"concept","description":"B"}],"relations":[]}"""
                    } else {
                        """{"entities":[{"name":"A","type":"concept","description":"Brief"}],"relations":[{"source":"A","target":"B","description":"A relates to B","keywords":"related"}]}"""
                    }
                ChatResponse.builder().aiMessage(AiMessage(response)).build()
            }
            val chunks = mapOf("chunk" to mapOf("content" to "A and B", "file_path" to "source.txt"))
            val (nodes, edges) = extractEntities(chunks, mapOf("llm_model_func" to chat))
            assertEquals("A more detailed description", nodes.getValue("A").single().description)
            assertEquals("concept", nodes.getValue("B").single().entityType)
            assertEquals("source.txt", edges.getValue("A#B").single().filePath)
            val (limited, _) =
                extractEntities(chunks, mapOf("llm_model_func" to chat, "max_extract_input_tokens" to 1)) { text ->
                    text.map(Char::code)
                }
            assertEquals("Brief", limited.getValue("A").single().description)
            verify(exactly = 3) { chat.chat(any<ChatRequest>()) }
        }

    @Test
    fun `new relation evidence adds to a stored boost and a retry adds nothing`() =
        runBlocking {
            val graph = InMemoryGraphStorage("test", "test", embeddingFunc = mockk())
            val vectors = mockk<BaseVectorStorage>(relaxed = true)
            graph.upsertEdge("A", "B", mapOf("source_id" to "old", "weight" to "9.5", "keywords" to "z, a", "file_path" to "old.txt"))
            val edge = RelationExtractionResult("B", "A", "New evidence", "b,a", 1.0, "new", "new.txt")
            repeat(2) { mergeNodesAndEdges(emptyMap(), mapOf("A#B" to listOf(edge)), graph, vectors, vectors) }
            val updated = assertNotNull(graph.getEdge("A", "B"))
            val sep = Constants.GRAPH_FIELD_SEP
            assertEquals("10.5", updated["weight"])
            assertEquals("a,b,z", updated["keywords"])
            assertEquals("old${sep}new", updated["source_id"])
            assertEquals("old.txt${sep}new.txt", updated["file_path"])
            coVerify(exactly = 2) {
                vectors.upsert(match { batch -> batch.values.single()["source_id"] == "old${sep}new" })
            }
        }

    @Test
    fun `summarizes unique fragments and does not summarize them again on retry`() =
        runBlocking {
            val graph = InMemoryGraphStorage("test", "test", embeddingFunc = mockk())
            val vectors = mockk<BaseVectorStorage>(relaxed = true)
            val model = mockk<ChatModel>()
            every { model.chat(any<String>()) } answers {
                assertTrue(firstArg<String>().contains("Longer evidence"))
                assertTrue(firstArg<String>().contains("Short"))
                "Combined description"
            }
            val summary =
                GraphMergeText(
                    mapOf("summary_model_func" to model, "force_llm_summary_on_merge" to 2),
                    { it.map(Char::code) },
                )
            val contributions =
                mapOf(
                    "A" to
                        listOf(
                            EntityExtractionResult("A", "concept", "Short", "one"),
                            EntityExtractionResult("A", "concept", "Longer evidence", "two"),
                        ),
                )
            repeat(2) {
                mergeNodesAndEdges(contributions, emptyMap(), graph, vectors, vectors, describe = summary::describe)
            }
            assertEquals("Combined description", graph.getNode("A")?.get("description"))
            verify(exactly = 1) { model.chat(any<String>()) }
        }

    @Test
    fun `only embedding content is capped and the prefix preserves Unicode code points`() =
        runBlocking {
            val graph = InMemoryGraphStorage("test", "test", embeddingFunc = mockk())
            val vectors = mockk<BaseVectorStorage>(relaxed = true)
            val text = GraphMergeText(mapOf("embedding_token_limit" to 3), { it.codePoints().toArray().toList() })
            val nodes = mapOf("A" to listOf(EntityExtractionResult("A", "concept", "🧪 full evidence", "chunk")))
            mergeNodesAndEdges(nodes, emptyMap(), graph, vectors, vectors, embeddingContent = text::forEmbedding)
            assertEquals("🧪 full evidence", graph.getNode("A")?.get("description"))
            coVerify { vectors.upsert(match { it.values.single()["content"] == "A\n🧪" }) }
        }

    @Test
    fun `repairs initial and follow-up model JSON before graph extraction`() =
        runBlocking {
            val chat = mockk<ChatModel>()
            every { chat.chat(any<ChatRequest>()) } returnsMany
                listOf(
                    ChatResponse
                        .builder()
                        .aiMessage(
                            AiMessage("{entities:[{name:'東京',type:location,description:'日本の都市'}],relations:[]"),
                        ).build(),
                    ChatResponse
                        .builder()
                        .aiMessage(
                            AiMessage(
                                "{entities:[{name:'京都',type:location,description:'古都'}],relations:[{source:'東京',target:'京都',description:'日本の都市',keywords:'地理'}",
                            ),
                        ).build(),
                )
            val (nodes, relations) =
                extractEntities(
                    mapOf("chunk" to mapOf("content" to "東京と京都")),
                    mapOf("llm_model_func" to chat),
                )
            assertEquals(setOf("東京", "京都"), nodes.keys)
            assertEquals(
                "地理",
                relations.values
                    .single()
                    .single()
                    .keywords,
            )
        }
}
