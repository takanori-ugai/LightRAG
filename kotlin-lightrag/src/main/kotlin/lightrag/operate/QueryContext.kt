package lightrag.operate

import io.github.oshai.kotlinlogging.KotlinLogging
import lightrag.core.QueryParam
import lightrag.core.types.BaseKVStorage
import java.nio.file.Files
import java.nio.file.Path

private const val CHUNK_TOKEN_RESERVE = 200
private const val HEADING_SEPARATOR = " → "
private val placeholders = Regex("\\{\\{|}}|\\{([a-z_]+)}")
private val headingWhitespace = Regex("(?U)\\s+")

private val logger = KotlinLogging.logger {}

internal fun loadUserPromptPrefix(env: Map<String, String>): String {
    val name = env["USER_PROMPT_PREFIX_FILE"]?.trim().orEmpty()
    if (name.isEmpty()) return env["USER_PROMPT_PREFIX"].orEmpty()
    return try {
        require('/' !in name && '\\' !in name && name.substringAfterLast('.', "").lowercase() in setOf("md", "txt"))
        val promptDir = env["PROMPT_DIR"]?.trim()?.takeIf { it.isNotEmpty() } ?: "./prompts"
        val expanded = if (promptDir.startsWith("~/")) {
            Path.of(System.getProperty("user.home"), promptDir.drop(2))
        } else {
            Path.of(promptDir)
        }
        val root = expanded.resolve("user_prompt").toRealPath()
        val file = root.resolve(name).toRealPath()
        require(file.startsWith(root) && Files.isRegularFile(file))
        Files.readString(file)
    } catch (e: Exception) {
        logger.warn { "Could not load USER_PROMPT_PREFIX_FILE (${e.javaClass.simpleName}); omitting the prefix" }
        ""
    }
}

/** Replace template slots in one pass so inserted document text stays literal. */
internal fun renderQueryTemplate(template: String, values: Map<String, String>): String =
    placeholders.replace(template) { match ->
        when (match.value) {
            "{{" -> "{"
            "}}" -> "}"
            else -> values[match.groupValues[1]] ?: match.value
        }
    }

internal fun renderQuerySystemPrompt(
    template: String,
    queryParam: QueryParam,
    config: Map<String, Any?>,
    context: String,
): String {
    val prefix = if (queryParam.disableUserPromptPrefix) "" else (config["user_prompt_prefix"] as? String).orEmpty()
    val instructions = prefix + queryParam.userPrompt.orEmpty()
    return renderQueryTemplate(template, mapOf(
        "response_type" to (queryParam.responseType?.takeIf { it.isNotEmpty() } ?: "Multiple Paragraphs"),
        "user_prompt" to (if (instructions.isEmpty()) "n/a" else "\n\n$instructions"),
        "context_data" to context,
        "content_data" to context,
    ))
}

internal data class RenderedQueryContext(
    val chunks: List<Map<String, Any?>>,
    val references: List<Map<String, String>>,
    val context: String,
    val prompt: String,
)

internal fun renderReferenceList(references: List<Map<String, String>>): String =
    references.joinToString("\n") { "[${it["reference_id"]}] ${it["file_path"]}" }

internal fun fitQueryContext(
    candidates: List<Map<String, Any?>>,
    query: String,
    maxTokens: Int,
    tokenizer: ((String) -> List<Int>)?,
    renderContext: (String, String) -> String,
    renderPrompt: (String) -> String,
): RenderedQueryContext? {
    val querySize = tokenizer?.invoke(query)?.size ?: 0
    val promptBudget = maxTokens.toLong() - querySize
    val emptyContext = renderContext("", "")
    val emptyPrompt = renderPrompt(emptyContext)
    val baseSize = tokenizer?.invoke(emptyPrompt)?.size ?: 0
    if (tokenizer != null && baseSize > promptBudget) return null
    val chunkBudget = promptBudget - baseSize - CHUNK_TOKEN_RESERVE

    // Keep a ranked prefix of whole chunks. References are recomputed for
    // every candidate prefix because file frequencies can change its IDs.
    if (tokenizer == null || chunkBudget > 0) {
        for (size in candidates.size downTo 1) {
            val (references, chunks) = generateReferenceListFromChunks(candidates.subList(0, size))
            val rows = renderChunksContext(chunks)
            if (tokenizer != null && tokenizer(rows).size > chunkBudget) continue
            val context = renderContext(rows, renderReferenceList(references))
            val prompt = renderPrompt(context)
            if (tokenizer == null || tokenizer(prompt).size <= promptBudget) {
                return RenderedQueryContext(chunks, references, context, prompt)
            }
        }
    }
    return RenderedQueryContext(emptyList(), emptyList(), emptyContext, emptyPrompt)
}

internal suspend fun attachContextHeadings(
    chunks: List<Map<String, Any?>>,
    config: Map<String, Any?>,
    storage: BaseKVStorage?,
    tokenizer: ((String) -> List<Int>)?,
): List<Map<String, Any?>> {
    if (config["enable_content_headings"] == false) return chunks.map { it - "content_headings" }
    return chunks.map { chunk ->
        val id = chunk["chunk_id"] as? String
        val existing = headingPath(chunk)
        val path = existing.ifEmpty {
            if (chunk["source_type"] in listOf("entity", "relation")) "" else {
                id?.let { storage?.getById(it) }?.let(::headingPath).orEmpty()
            }
        }
        val heading = fitHeading(path, tokenizer)
        if (heading.isEmpty()) chunk - "content_headings" else chunk + ("content_headings" to heading)
    }
}

private fun headingPath(record: Map<String, Any?>): String {
    (record["content_headings"] as? String)?.takeIf { it.isNotBlank() }?.let { return it }
    val nested = record["heading"] as? Map<*, *>
    val parents = (nested?.get("parent_headings") ?: record["parent_headings"]) as? List<*> ?: return ""
    return parents.filterIsInstance<String>().map {
        val cleaned = it.replace('→', ' ').filter { c ->
            c in "\t\n\r\u000c\u000b" || (!c.isISOControl() && Character.getType(c) != Character.FORMAT.toInt())
        }.replace(headingWhitespace, " ").trim()
        if (cleaned.codePointCount(0, cleaned.length) <= 80) cleaned
        else cleaned.substring(0, cleaned.offsetByCodePoints(0, 79)).trimEnd() + "…"
    }.filter { it.isNotEmpty() }.joinToString(HEADING_SEPARATOR)
}

private fun fitHeading(path: String, tokenizer: ((String) -> List<Int>)?): String {
    if (path.isEmpty() || tokenizer == null || tokenizer(path).size <= 256) return path
    val levels = path.split(HEADING_SEPARATOR)
    val collapsed = if (levels.size >= 3) listOf(levels.first(), "…", levels.last()).joinToString(HEADING_SEPARATOR) else path
    if (tokenizer(collapsed).size <= 256) return collapsed
    val length = collapsed.codePointCount(0, collapsed.length)
    for (size in minOf(length, 256) downTo 0) {
        val prefix = collapsed.substring(0, collapsed.offsetByCodePoints(0, size)).trimEnd() + "…"
        if (tokenizer(prefix).size <= 256) return prefix
    }
    return ""
}
