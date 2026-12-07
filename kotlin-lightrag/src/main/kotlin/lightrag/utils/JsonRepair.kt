package lightrag.utils

import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.math.BigDecimal

private const val MAX_INPUT_CHARS = 2 * 1024 * 1024
private const val MAX_NESTING = 256
private val thoughtBlock = Regex("<think>.*?</think>", setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL))
private val jsonFence = Regex("\\A```(?:json)?[ \\t]*\\r?\\n([\\s\\S]*?)\\r?\\n?```\\z", RegexOption.IGNORE_CASE)
private val jsonNumber = Regex("-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
private val numberLike = Regex("[+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
private val quotes = mapOf('"' to '"', '\'' to '\'', '“' to '”', '‘' to '’')

/** Recover JSON values from incomplete or loosely formatted input using Kotlin/JVM. */
object JsonRepair {
    fun repair(text: String): JsonElement {
        require(text.length <= MAX_INPUT_CHARS) { "JSON repair input exceeds 2 MiB of UTF-16 code units" }
        return parseStrictJson(text) ?: RepairParser(text.removePrefix("\uFEFF")).parse()
    }
}

internal fun parseStrictJson(text: String): JsonElement? {
    val root =
        try {
            Json.parseToJsonElement(text)
        } catch (_: SerializationException) {
            return null
        }
    // The kotlinx JSON tree accepts some unquoted values as JsonPrimitive.
    // Validate those lexemes before letting them bypass repair.
    val pending = ArrayDeque<JsonElement>()
    pending.add(root)
    while (pending.isNotEmpty()) {
        when (val value = pending.removeLast()) {
            is JsonObject -> {
                pending.addAll(value.values)
            }

            is JsonArray -> {
                pending.addAll(value)
            }

            is JsonPrimitive -> {
                if (!value.isString && value !== JsonNull &&
                    value.content != "true" && value.content != "false" && !jsonNumber.matches(value.content)
                ) {
                    return null
                }
            }
        }
    }
    return root
}

internal fun cleanModelJson(text: String): String {
    val cleaned = thoughtBlock.replace(text, "").trim()
    return jsonFence
        .matchEntire(cleaned)
        ?.groupValues
        ?.get(1)
        ?.trim() ?: cleaned
}

internal fun repairModelJson(text: String): JsonElement? =
    try {
        JsonRepair.repair(text)
    } catch (_: IllegalArgumentException) {
        null
    }

private class RepairParser(
    private val source: String,
) {
    private var cursor = 0
    private val current get() = source.getOrNull(cursor)

    fun parse(): JsonElement {
        val values = mutableListOf<JsonElement>()
        var commaSeparated = false
        while (cursor < source.length) {
            skipTrivia()
            val start = cursor
            val value =
                when (current) {
                    '{', '[' -> readValue(0)
                    '(' -> if (looksLikeParenthesizedValue()) readValue(0) else null
                    else -> null
                }
            if (value != null) {
                if (!commaSeparated && values.lastOrNull()?.let { sameShape(it, value) } == true) {
                    values[values.lastIndex] = value
                } else {
                    values.add(value)
                }
                commaSeparated = false
            } else if (current == ',') {
                commaSeparated = true
            }
            if (cursor == start) cursor++
        }
        return when (values.size) {
            0 -> JsonPrimitive("")
            1 -> values.single()
            else -> JsonArray(values)
        }
    }

    private fun readValue(
        depth: Int,
        closing: Char? = null,
    ): JsonElement {
        require(depth < MAX_NESTING) { "JSON repair nesting exceeds $MAX_NESTING levels" }
        skipTrivia()
        return when (val char = current) {
            '{' -> {
                cursor++
                skipTrivia()
                if (current == '}' || current == null || looksLikeMember(cursor)) {
                    readObject(depth + 1)
                } else {
                    readArray('}', depth + 1)
                }
            }

            '[' -> {
                cursor++
                readArray(']', depth + 1)
            }

            '(' -> {
                cursor++
                val result = readArray(')', depth + 1)
                val end = if (source.getOrNull(cursor - 1) == ')') cursor - 1 else cursor
                var previous = end - 1
                while (source.getOrNull(previous)?.isWhitespace() == true) previous--
                if (result.size == 1 && source.getOrNull(previous) != ',') result.single() else result
            }

            in quotes.keys -> {
                JsonPrimitive(readQuoted(requireNotNull(char), closing = closing))
            }

            else -> {
                readBare(closing)
            }
        }
    }

    private fun readObject(depth: Int): JsonObject {
        val entries = linkedMapOf<String, JsonElement>()
        while (true) {
            skipSeparators()
            if (current == '}' || current == null || current == ']' || current == ')') break
            val start = cursor
            val character = current
            val name = if (character in quotes.keys) readQuoted(requireNotNull(character), key = true) else readKey()
            skipTrivia()
            if (current == ':' || current == '=') cursor++
            skipTrivia()
            entries[name] =
                if (current == null || atAny(",;}]") || current == ')') {
                    JsonPrimitive("")
                } else {
                    readValue(depth, '}')
                }
            if (cursor == start) cursor++
        }
        if (current == '}') cursor++
        return JsonObject(entries)
    }

    private fun readArray(
        closing: Char,
        depth: Int,
    ): JsonArray {
        val entries = mutableListOf<JsonElement>()
        while (true) {
            skipSeparators()
            if (current == closing || current == null || atAny("]})")) break
            val start = cursor
            val item = if (closing == ']' && looksLikeMember(cursor)) readObject(depth) else readValue(depth, closing)
            if (cursor == start) {
                cursor++
            } else if (item != JsonPrimitive("...")) {
                entries.add(item)
            }
        }
        if (current == closing) cursor++
        return JsonArray(entries)
    }

    private fun readKey(): String {
        val start = cursor
        while (current != null && !atAny(":=,;{}[]()")) cursor++
        return source.substring(start, cursor).trim()
    }

    private fun readQuoted(
        opening: Char,
        key: Boolean = false,
        closing: Char? = null,
    ): String {
        val quote = quotes.getValue(opening)
        var nextQuote = -2
        cursor++
        return buildString {
            while (cursor < source.length) {
                val char = source[cursor]
                if (char == quote && endsQuotedValue(key, closing)) {
                    cursor++
                    break
                }
                if (!key && char == closing) {
                    if (nextQuote != -1 && nextQuote <= cursor) nextQuote = source.indexOf(quote, cursor + 1)
                    if (nextQuote == -1) break
                }
                if (!key && closing == '}' && char in ",\n" && looksLikeMember(cursor + 1, quotedOnly = true) &&
                    hasUnclosedStringBeforeMember(quote)
                ) {
                    break
                }
                cursor++
                when (char) {
                    '\\' -> append(readEscape())
                    else -> append(char)
                }
            }
        }
    }

    private fun endsQuotedValue(
        key: Boolean,
        closing: Char?,
    ): Boolean {
        val next = afterWhitespace(cursor + 1)
        val char = source.getOrNull(next) ?: return true
        if (key) return char == ':' || char == '=' || char in ",;}]"
        if (char in ",;]})" || char == '#' || source.startsWith("//", next) || source.startsWith("/*", next)) return true
        if (closing == '}' && looksLikeMember(next)) return true
        return closing != '}' && next > cursor + 1 &&
            (char in quotes.keys || char in "[{" || char.isDigit() || char == '-')
    }

    private fun hasUnclosedStringBeforeMember(quote: Char): Boolean {
        val next = afterWhitespace(cursor + 1)
        return source.getOrNull(next) == quote
    }

    private fun readEscape(): String {
        val escaped = current ?: return "\\"
        cursor++
        return when (escaped) {
            'b' -> {
                "\b"
            }

            'f' -> {
                "\u000c"
            }

            'n' -> {
                "\n"
            }

            'r' -> {
                "\r"
            }

            't' -> {
                "\t"
            }

            '"', '\'', '\\', '/' -> {
                escaped.toString()
            }

            'u' -> {
                val hex = source.getOrNull(cursor + 3)?.let { source.substring(cursor, cursor + 4) }
                val value = hex?.toIntOrNull(16)
                if (value == null) {
                    "\\u"
                } else {
                    cursor += 4
                    value.toChar().toString()
                }
            }

            else -> {
                "\\$escaped"
            }
        }
    }

    private fun readBare(closing: Char?): JsonElement {
        val start = cursor
        var firstWord = true
        while (current != null && !atAny(",;]}()")) {
            val char = source[cursor]
            if (char.isWhitespace()) {
                if (firstWord && asLiteral(source.substring(start, cursor)) != null) break
                firstWord = false
                if (char == '\n' && closing == '}' && looksLikeMember(cursor + 1)) break
            }
            cursor++
        }
        val text = source.substring(start, cursor).trim()
        return asLiteral(text) ?: JsonPrimitive(text)
    }

    private fun asLiteral(text: String): JsonElement? =
        when (text.lowercase()) {
            "true" -> {
                JsonPrimitive(true)
            }

            "false" -> {
                JsonPrimitive(false)
            }

            "null" -> {
                JsonNull
            }

            else -> {
                val cleaned = text.replace("_", "")
                if (!numberLike.matches(cleaned)) null else runCatching { JsonPrimitive(BigDecimal(cleaned)) }.getOrNull()
            }
        }

    private fun looksLikeMember(
        offset: Int,
        quotedOnly: Boolean = false,
    ): Boolean {
        var index = afterWhitespace(offset)
        val first = source.getOrNull(index) ?: return false
        val quote = quotes[first]
        if (quote != null) {
            index++
            while (index < source.length && source[index] != quote && source[index] != '\n') {
                index += if (source[index] == '\\') 2 else 1
            }
            if (source.getOrNull(index) != quote) return false
            index++
        } else {
            if (quotedOnly || !(first.isLetterOrDigit() || first == '_' || first == '$')) return false
            while (source.getOrNull(index)?.let { it.isLetterOrDigit() || it in "_-.$" } == true) index++
        }
        return source.getOrNull(afterWhitespace(index)) in listOf(':', '=')
    }

    private fun looksLikeParenthesizedValue(): Boolean {
        val next = source.getOrNull(afterWhitespace(cursor + 1)) ?: return false
        val start = afterWhitespace(cursor + 1)
        return next.isDigit() || next in "[{(-" || next in quotes.keys ||
            listOf("true", "false", "null").any { source.startsWith(it, start, ignoreCase = true) }
    }

    private fun skipSeparators() {
        skipTrivia()
        while (current == ',' || current == ';') {
            cursor++
            skipTrivia()
        }
    }

    private fun skipTrivia() {
        while (true) {
            cursor = afterWhitespace(cursor)
            when {
                source.startsWith("/*", cursor) -> {
                    val end = source.indexOf("*/", cursor + 2)
                    cursor = if (end < 0) source.length else end + 2
                }

                source.startsWith("//", cursor) || current == '#' -> {
                    val end = source.indexOf('\n', cursor)
                    cursor = if (end < 0) source.length else end + 1
                }

                else -> {
                    return
                }
            }
        }
    }

    private fun atAny(characters: String): Boolean = current?.let { it in characters } == true

    private fun afterWhitespace(offset: Int): Int {
        var index = offset
        while (source.getOrNull(index)?.isWhitespace() == true) index++
        return index
    }

    private fun sameShape(
        left: JsonElement,
        right: JsonElement,
    ): Boolean =
        when (left) {
            is JsonObject -> {
                right is JsonObject && left.keys == right.keys &&
                    left.all { (key, value) -> sameShape(value, right.getValue(key)) }
            }

            is JsonArray -> {
                right is JsonArray && left.size == right.size &&
                    left.indices.all { sameShape(left[it], right[it]) }
            }

            is JsonPrimitive -> {
                right is JsonPrimitive && scalarKind(left) == scalarKind(right)
            }
        }

    private fun scalarKind(value: JsonPrimitive): String =
        when {
            value === JsonNull -> "null"
            value.isString -> "string"
            value.content == "true" || value.content == "false" -> "bool"
            value.content.any { it in ".eE" } -> "decimal"
            else -> "integer"
        }
}
