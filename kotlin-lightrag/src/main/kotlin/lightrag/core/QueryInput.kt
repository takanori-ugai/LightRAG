package lightrag.core

import kotlinx.serialization.json.Json

internal val queryModes = setOf("local", "global", "hybrid", "mix", "naive", "bypass")

internal class InvalidQueryInput(
    message: String,
) : IllegalArgumentException(message)

private val wideQueryRanges =
    arrayOf(
        0x1100..0x11FF,
        0x2E80..0x33FF,
        0x3400..0x4DBF,
        0x4E00..0x9FFF,
        0xA960..0xA97F,
        0xAC00..0xD7FF,
        0xF900..0xFAFF,
        0xFE30..0xFE4F,
        0xFF00..0xFFEE,
        0x16FE0..0x16FFF,
        0x1AFF0..0x1B2FF,
        0x20000..0x3FFFD,
    )

internal fun normalizedQueryInput(
    query: String,
    mode: String,
): String {
    if (mode !in queryModes) throw InvalidQueryInput("Unsupported query mode: $mode")
    val text = query.trim()
    if (text.isEmpty()) throw InvalidQueryInput("Query must not be empty.")
    if (mode == "bypass") return text
    var weight = 0
    val characters = text.codePoints().iterator()
    while (characters.hasNext()) {
        val value = characters.nextInt()
        weight += if (wideQueryRanges.any { value in it }) 2 else 1
        if (weight >= 3) return text
    }
    throw InvalidQueryInput(
        "RAG query is too short. Enter at least 3 English characters or an equivalent combination where each Chinese, Japanese or Korean character counts as 2.",
    )
}

internal data class OllamaQueryInput(
    val query: String,
    val mode: String,
    val onlyNeedContext: Boolean,
    val userPrompt: String?,
)

private val ollamaInstructions = Regex("^/([a-z]*)\\[([^\\r\\n]*?)]([\\s\\S]*)")
private val ollamaContextModes = listOf("local", "global", "hybrid", "naive", "mix")

internal fun parseOllamaQuery(input: String): OllamaQueryInput {
    val bracket = ollamaInstructions.matchEntire(input)
    val userPrompt = bracket?.groupValues?.get(2)
    val text =
        if (bracket == null) {
            input
        } else {
            val mode = bracket.groupValues[1]
            val remaining = bracket.groupValues[3].trimStart()
            if (mode.isEmpty()) remaining else "/$mode $remaining"
        }
    for (mode in queryModes) {
        val prefix = "/$mode "
        if (text.startsWith(prefix)) return OllamaQueryInput(text.removePrefix(prefix).trimStart(), mode, false, userPrompt)
    }
    for (mode in ollamaContextModes) {
        val prefix = if (mode == "mix") listOf("/context", "/mixcontext") else listOf("/${mode}context")
        for (candidate in prefix) {
            if (text.startsWith(candidate) && (text.length == candidate.length || text[candidate.length].isWhitespace())) {
                return OllamaQueryInput(text.removePrefix(candidate).trimStart(), mode, true, userPrompt)
            }
        }
    }
    return OllamaQueryInput(text, "mix", false, userPrompt)
}

internal fun validateQueryRequestText(
    query: String,
    userPrompt: String?,
    history: List<Map<String, String>>,
) {
    if (query.codePointCount(0, query.length) > 64 * 1024 || userPrompt.orEmpty().let { it.codePointCount(0, it.length) } > 64 * 1024) {
        throw InvalidQueryInput("Query and user_prompt must each contain at most 65536 characters.")
    }
    if (history.size > 128 ||
        history.any { message ->
            message["role"] !in setOf("user", "assistant", "system") ||
                (message["role"] == "system" && message["content"].isNullOrBlank()) ||
                (message["content"]?.let { it.codePointCount(0, it.length) } ?: Int.MAX_VALUE) > 32 * 1024
        }
    ) {
        throw InvalidQueryInput("Invalid conversation_history.")
    }
    val encodedHistory = Json.encodeToString(history)
    val total =
        query.codePointCount(0, query.length) + userPrompt.orEmpty().let { it.codePointCount(0, it.length) } +
            encodedHistory.codePointCount(0, encodedHistory.length)
    if (total > 128 * 1024) throw InvalidQueryInput("Total request text exceeds 131072 characters.")
}
