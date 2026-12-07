package lightrag.operate

import io.mockk.coEvery
import io.mockk.mockk
import kotlinx.coroutines.runBlocking
import lightrag.core.QueryParam
import lightrag.core.types.BaseKVStorage
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class QueryContextTest {
    @get:Rule
    val temp = TemporaryFolder()

    private val tokenizer: (String) -> List<Int> = { it.codePoints().toArray().toList() }

    @Test
    fun `history uses the same budget as the query and system prompt`() {
        val result =
            fitQueryContext(
                emptyList(),
                "query",
                20,
                tokenizer,
                { _, _ -> "" },
                { "system" },
                history = listOf(mapOf("role" to "user", "content" to "an earlier question")),
            )
        assertNull(result)
        assertEquals("x}} {unknown}", renderQueryTemplate("{known}}} {unknown}", mapOf("known" to "x")))
    }

    @Test
    fun `loads a verbatim prefix file and rejects paths outside the prefix folder`() {
        val root = temp.newFolder()
        root.resolve("user_prompt").mkdir()
        root.resolve("user_prompt/prefix.md").writeText("Instructions\n\n")
        val env = mapOf("PROMPT_DIR" to root.path, "USER_PROMPT_PREFIX" to "Inline")
        assertEquals("Inline", loadUserPromptPrefix(env))
        assertEquals("Instructions\n\n", loadUserPromptPrefix(env + ("USER_PROMPT_PREFIX_FILE" to "prefix.md")))
        assertEquals("", loadUserPromptPrefix(env + ("USER_PROMPT_PREFIX_FILE" to "../prefix.md")))
    }

    @Test
    fun `fits whole rows and recomputes references when long paths overflow the prompt`() {
        val chunks =
            listOf(
                mapOf("chunk_id" to "one", "content" to "first", "file_path" to "first.txt"),
                mapOf("chunk_id" to "two", "content" to "second", "file_path" to "x".repeat(420)),
                mapOf("chunk_id" to "three", "content" to "third", "file_path" to "x".repeat(420)),
            )
        val result =
            assertNotNull(
                fitQueryContext(
                    chunks,
                    "query",
                    450,
                    tokenizer,
                    { rows, refs -> "$rows\n$refs" },
                    { "Instructions\n$it" },
                ),
            )
        assertEquals(listOf("one"), result.chunks.map { it["chunk_id"] })
        assertEquals(listOf(mapOf("reference_id" to "1", "file_path" to "first.txt")), result.references)
        assertEquals("1", result.chunks.single()["reference_id"])
        assertTrue(tokenizer(result.prompt).size + tokenizer("query").size <= 450)
        assertNull(fitQueryContext(chunks, "query", 1, tokenizer, { rows, _ -> rows }, { "Instructions\n$it" }))
    }

    @Test
    fun `document data and user instructions containing slots stay literal`() {
        val content =
            renderQueryTemplate(
                "{text_chunks_str}|{reference_list_str}",
                mapOf(
                    "text_chunks_str" to "{reference_list_str}",
                    "reference_list_str" to "[1] source.txt",
                ),
            )
        val config = mapOf("user_prompt_prefix" to "Preface\n")
        val param = QueryParam(userPrompt = "{context_data}")
        assertEquals(
            "\n\nPreface\n{context_data}|{reference_list_str}|[1] source.txt",
            renderQuerySystemPrompt("{user_prompt}|{context_data}", param, config, content),
        )
        assertEquals(
            "\n\n{context_data}|{reference_list_str}|[1] source.txt",
            renderQuerySystemPrompt("{user_prompt}|{context_data}", param.copy(disableUserPromptPrefix = true), config, content),
        )
    }

    @Test
    fun `loads parent headings and serializes them with the same citation and text`() =
        runBlocking {
            val storage = mockk<BaseKVStorage>()
            coEvery { storage.getById("one") } returns
                mapOf(
                    "heading" to
                        mapOf(
                            "parent_headings" to listOf("Top\nsection", "Parent → subsection"),
                            "heading" to "Child",
                        ),
                )
            val chunks = listOf(mapOf("chunk_id" to "one", "content" to "🧪 text", "file_path" to "source.txt"))
            val annotated = attachContextHeadings(chunks, emptyMap(), storage, tokenizer)
            val rendered =
                assertNotNull(
                    fitQueryContext(
                        annotated,
                        "query",
                        600,
                        tokenizer,
                        { rows, refs -> "$rows\n$refs" },
                        { it },
                    ),
                )
            assertEquals("Top section → Parent subsection", rendered.chunks.single()["content_headings"])
            assertTrue(rendered.context.contains("\"content_headings\":\"Top section → Parent subsection\""))
            assertTrue(rendered.context.contains("[1] source.txt"))
            assertEquals(chunks, attachContextHeadings(annotated, mapOf("enable_content_headings" to false), storage, tokenizer))
        }
}
