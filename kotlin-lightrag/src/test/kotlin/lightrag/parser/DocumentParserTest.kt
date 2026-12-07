package lightrag.parser

import kotlinx.coroutines.runBlocking
import org.apache.pdfbox.pdmodel.PDDocument
import org.apache.pdfbox.pdmodel.PDPage
import org.apache.pdfbox.pdmodel.PDPageContentStream
import org.apache.pdfbox.pdmodel.font.PDType1Font
import org.apache.pdfbox.pdmodel.font.Standard14Fonts
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class DocumentParserTest {
    @Test
    fun `reads native DOCX paragraphs and tabs`() =
        runBlocking {
            val xml =
                """
                <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
                    <w:body>
                        <w:p><w:r><w:t>Heading</w:t></w:r></w:p>
                        <w:p><w:r><w:t>First</w:t><w:tab/><w:t>Second</w:t></w:r></w:p>
                    </w:body>
                </w:document>
                """.trimIndent()
            assertEquals("Heading\nFirst\tSecond", DocumentParser().parse("native.docx", docx(xml)))
        }

    @Test
    fun `rejects external XML entities and malformed UTF-8`() =
        runBlocking {
            val parser = DocumentParser()
            assertFailsWith<IllegalArgumentException> {
                parser.parse("file.docx", docx("""<!DOCTYPE x [<!ENTITY file SYSTEM "file:///example.txt">]><x>&file;</x>"""))
            }
            assertFailsWith<IllegalArgumentException> {
                parser.parse("file.txt", byteArrayOf(0xC3.toByte(), 0x28))
            }
            Unit
        }

    @Test
    fun `reads the PDF text layer`() =
        runBlocking {
            val output = ByteArrayOutputStream()
            PDDocument().use { document ->
                val page = PDPage()
                document.addPage(page)
                PDPageContentStream(document, page).use { stream ->
                    stream.beginText()
                    stream.setFont(PDType1Font(Standard14Fonts.FontName.HELVETICA), 12f)
                    stream.newLineAtOffset(50f, 50f)
                    stream.showText("PDF text layer")
                    stream.endText()
                }
                document.save(output)
            }
            assertEquals("PDF text layer", DocumentParser().parse("file.pdf", output.toByteArray()).trim())
        }

    @Test
    fun `Python bridge converts native sidecar blocks to text`() =
        runBlocking {
            val python = System.getenv("LIGHTRAG_PARSER_PYTHON")
            assumeTrue("An installed Python LightRAG is required", !python.isNullOrBlank())
            val fixture = File("../tests/parser/docx/golden/extract_characterization/supsub_and_soft_break.docx")
            assertTrue(DocumentParser(python).parse(fixture.name, fixture.readBytes(), "native").isNotBlank())
        }

    private fun docx(xml: String): ByteArray {
        val bytes = ByteArrayOutputStream()
        ZipOutputStream(bytes).use {
            it.putNextEntry(ZipEntry("word/document.xml"))
            it.write(xml.toByteArray())
            it.closeEntry()
        }
        return bytes.toByteArray()
    }
}
