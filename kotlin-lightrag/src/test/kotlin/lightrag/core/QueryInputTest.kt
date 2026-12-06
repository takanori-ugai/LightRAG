package lightrag.core

import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class QueryInputTest {
    @Test
    fun `retrieval counts Unicode code points and recognizes wide CJK blocks`() {
        assertEquals("東京", normalizedQueryInput(" 東京 ", "mix"))
        assertEquals("𠀀a", normalizedQueryInput("𠀀a", "naive"))
        assertEquals("ᅡᄀ", normalizedQueryInput("ᅡᄀ", "local"))
        assertFailsWith<InvalidQueryInput> { normalizedQueryInput("ai", "mix") }
        assertFailsWith<InvalidQueryInput> { normalizedQueryInput("😀a", "mix") }
        assertFailsWith<InvalidQueryInput> { normalizedQueryInput("東", "mix") }
        assertEquals("a", normalizedQueryInput(" a ", "bypass"))
        assertFailsWith<InvalidQueryInput> { normalizedQueryInput(" ", "bypass") }
        assertFailsWith<InvalidQueryInput> { normalizedQueryInput("question", "other") }
    }

    @Test
    fun `Ollama extracts mode and response instructions without dropping multiline questions`() {
        assertEquals(
            OllamaQueryInput("First line\nSecond line", "local", false, "Use bullets"),
            parseOllamaQuery("/local[Use bullets] First line\nSecond line"),
        )
        assertEquals(
            OllamaQueryInput("Question", "global", true, null),
            parseOllamaQuery("/globalcontext\tQuestion"),
        )
        assertEquals(OllamaQueryInput("/contextualize this", "mix", false, null), parseOllamaQuery("/contextualize this"))
        assertEquals(OllamaQueryInput("Question", "mix", false, "Instructions"), parseOllamaQuery("/[Instructions] Question"))
        assertEquals(OllamaQueryInput("", "local", false, "Instructions"), parseOllamaQuery("/local[Instructions]"))
        assertEquals(OllamaQueryInput("Query\n", "bypass", false, null), parseOllamaQuery("/bypass Query\n"))
    }
}
