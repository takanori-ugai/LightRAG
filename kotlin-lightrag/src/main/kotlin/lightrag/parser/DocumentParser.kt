package lightrag.parser

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.apache.pdfbox.Loader
import org.apache.pdfbox.text.PDFTextStripper
import java.io.ByteArrayInputStream
import java.nio.ByteBuffer
import java.nio.file.Files
import java.util.concurrent.TimeUnit
import java.util.zip.ZipFile
import javax.xml.stream.XMLInputFactory
import javax.xml.stream.XMLStreamConstants
import javax.xml.stream.XMLStreamException

private const val MAX_XML_BYTES = 32 * 1024 * 1024
private const val WORD_NAMESPACE = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
private val plainTextSuffixes =
    setOf(
        "txt",
        "md",
        "mdx",
        "rtf",
        "tex",
        "html",
        "htm",
        "csv",
        "json",
        "xml",
        "yaml",
        "yml",
        "log",
        "conf",
        "ini",
        "properties",
        "sql",
        "bat",
        "sh",
        "c",
        "h",
        "cpp",
        "hpp",
        "py",
        "java",
        "js",
        "ts",
        "swift",
        "go",
        "rb",
        "php",
        "css",
        "scss",
        "less",
        "tsv",
        "jsonl",
    )
private val engineHint = Regex("\\[(legacy|native|mineru|docling)\\]", RegexOption.IGNORE_CASE)

class DocumentParser(
    private val python: String? = null,
) {
    suspend fun parse(
        fileName: String,
        bytes: ByteArray,
        requestedEngine: String? = null,
    ): String {
        val suffix = fileName.substringAfterLast('.', "").lowercase()
        val engine =
            requestedEngine?.lowercase() ?: engineHint
                .find(fileName)
                ?.groupValues
                ?.get(1)
                ?.lowercase()
                ?: if (suffix == "docx") "native" else "legacy"

        return try {
            val text =
                when (engine) {
                    "legacy" -> {
                        when {
                            suffix in plainTextSuffixes -> {
                                Charsets.UTF_8
                                    .newDecoder()
                                    .decode(ByteBuffer.wrap(bytes))
                                    .toString()
                                    .removePrefix("\uFEFF")
                            }

                            suffix == "pdf" -> {
                                withContext(Dispatchers.IO) {
                                    Loader
                                        .loadPDF(
                                            bytes,
                                            System.getenv("PDF_DECRYPT_PASSWORD").orEmpty(),
                                        ).use { PDFTextStripper().getText(it) }
                                }
                            }

                            suffix == "docx" -> {
                                withContext(Dispatchers.IO) { readDocx(bytes) }
                            }

                            suffix in setOf("pptx", "xlsx") -> {
                                parseWithPython(engine, suffix, bytes)
                            }

                            else -> {
                                throw IllegalArgumentException("Unsupported file extension: .$suffix")
                            }
                        }
                    }

                    "native" -> {
                        require(suffix == "docx") { "The native parser requires a DOCX file" }
                        if (python == null) {
                            withContext(Dispatchers.IO) { readDocx(bytes) }
                        } else {
                            parseWithPython(engine, suffix, bytes)
                        }
                    }

                    "mineru", "docling" -> {
                        parseWithPython(engine, suffix, bytes)
                    }

                    else -> {
                        throw IllegalArgumentException("Unknown parser engine: $engine")
                    }
                }
            require(text.isNotBlank()) { "No text was extracted from $fileName" }
            text
        } catch (e: XMLStreamException) {
            throw IllegalArgumentException("Invalid DOCX content", e)
        } catch (e: java.io.IOException) {
            throw IllegalArgumentException("Could not read document content", e)
        }
    }

    private suspend fun parseWithPython(
        engine: String,
        suffix: String,
        bytes: ByteArray,
    ): String =
        runInterruptible(Dispatchers.IO) {
            val executable = python ?: throw IllegalArgumentException("$engine requires LIGHTRAG_PARSER_PYTHON")
            require(suffix.matches(Regex("[a-z0-9]+"))) { "Invalid file extension" }
            val directory = Files.createTempDirectory("lightrag-parser-").toFile()
            try {
                val input = directory.resolve("document.$suffix").apply { writeBytes(bytes) }
                val output = directory.resolve("extracted.txt")
                val arguments =
                    if (engine == "legacy") {
                        listOf(executable, "-c", LEGACY_EXTRACTOR, input.absolutePath, output.absolutePath)
                    } else {
                        listOf(
                            executable,
                            "-m",
                            "lightrag.parser.cli",
                            input.absolutePath,
                            "--engine",
                            engine,
                            "--sidecar-parent-dir",
                            directory.absolutePath,
                            "--preview",
                            "0",
                        )
                    }
                val process =
                    ProcessBuilder(arguments)
                        .redirectErrorStream(true)
                        .redirectOutput(ProcessBuilder.Redirect.DISCARD)
                        .start()
                try {
                    check(process.waitFor(180, TimeUnit.SECONDS)) { "Parser $engine timed out" }
                    check(process.exitValue() == 0) { "Parser $engine exited with code ${process.exitValue()}" }
                    if (engine == "legacy") {
                        check(output.isFile && output.length() <= MAX_XML_BYTES) { "Parsed document exceeds the text size limit" }
                        return@runInterruptible output.readText()
                    }
                    val blocks =
                        directory
                            .resolve("${input.name}.parsed")
                            .listFiles()
                            ?.singleOrNull { it.name.endsWith(".blocks.jsonl") }
                            ?: error("Parser $engine did not return document blocks")
                    check(blocks.length() <= MAX_XML_BYTES) { "Parsed document exceeds the text size limit" }
                    blocks.useLines { lines ->
                        lines
                            .drop(1)
                            .filter { it.isNotBlank() }
                            .mapNotNull { line ->
                                Json
                                    .parseToJsonElement(line)
                                    .jsonObject["content"]
                                    ?.jsonPrimitive
                                    ?.contentOrNull
                            }.joinToString("\n\n")
                    }
                } finally {
                    if (process.isAlive) process.destroyForcibly()
                }
            } finally {
                directory.deleteRecursively()
            }
        }
}

private fun readDocx(bytes: ByteArray): String {
    val temporary = Files.createTempFile("lightrag-docx-", ".docx")
    val document =
        try {
            Files.write(temporary, bytes)
            ZipFile(temporary.toFile()).use { zip ->
                val entry = requireNotNull(zip.getEntry("word/document.xml")) { "DOCX has no word/document.xml" }
                require(entry.size <= MAX_XML_BYTES) { "DOCX document XML exceeds the size limit" }
                zip.getInputStream(entry).use { it.readNBytes(MAX_XML_BYTES + 1) }
            }
        } finally {
            Files.deleteIfExists(temporary)
        }
    require(document.size <= MAX_XML_BYTES) { "DOCX document XML exceeds the size limit" }
    val factory = XMLInputFactory.newFactory()
    factory.setProperty(XMLInputFactory.SUPPORT_DTD, false)
    factory.setProperty(XMLInputFactory.IS_SUPPORTING_EXTERNAL_ENTITIES, false)
    val reader = factory.createXMLStreamReader(ByteArrayInputStream(document))
    return try {
        buildString {
            while (reader.hasNext()) {
                val event = reader.next()
                if (event == XMLStreamConstants.DTD) throw IllegalArgumentException("DTD is forbidden in DOCX")
                if (event != XMLStreamConstants.START_ELEMENT && event != XMLStreamConstants.END_ELEMENT) continue
                if (reader.namespaceURI != WORD_NAMESPACE) continue
                if (event == XMLStreamConstants.START_ELEMENT) {
                    when (reader.localName) {
                        "t" -> append(reader.elementText)
                        "tab" -> append('\t')
                        "br", "cr" -> append('\n')
                    }
                } else if (reader.localName == "p") {
                    append('\n')
                }
            }
        }.trim()
    } finally {
        reader.close()
    }
}

private val LEGACY_EXTRACTOR =
    """
    import sys
    from pathlib import Path
    from lightrag.parser.legacy.extractors import extract_text
    source, output = map(Path, sys.argv[1:])
    text = extract_text(source.read_bytes(), source.suffix, file_path=str(source))
    output.write_text(text, encoding="utf-8")
    """.trimIndent()
