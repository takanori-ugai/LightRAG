package lightrag.operate

private val paragraphTags = Regex("</?(?:p|br)\\s*/?>", RegexOption.IGNORE_CASE)
private val han = "[\\u4e00-\\u9fa5]"
private val latinOrSymbol = "[a-zA-Z0-9()\\[\\]@#\$%!&*+=_-]"
private val hanSpacing = Regex("(?U)(?<=$han)\\s+(?=$han|$latinOrSymbol)|(?<=$latinOrSymbol)\\s+(?=$han)")
private val adjacentQuotes = Regex("['\"]+(?=$han)|(?<=$han)['\"]+")
private val quotePairs = mapOf('"' to '"', '\'' to '\'', '“' to '”', '‘' to '’', '《' to '》')
private val reservedTypes = setOf("__proto__", "constructor", "prototype")
private val invalidType = Regex("[`'()<>|/\\\\]")
private val shortNumeric = Regex("[0-9.]{1,2}")

internal fun normalizeExtractedText(
    raw: String,
    identifier: Boolean = false,
): String {
    val clean =
        buildString {
            for (character in raw) {
                when (character) {
                    in 'Ａ'..'Ｚ', in 'ａ'..'ｚ', in '０'..'９', '－', '＋', '／', '＊', '（', '）', '，' -> {
                        append(character - 0xFEE0)
                    }

                    '—' -> {
                        append('-')
                    }

                    '　' -> {
                        append(' ')
                    }

                    else -> {
                        if (!character.isISOControl() || character in "\n\r\t") append(character)
                    }
                }
            }
        }.replace(paragraphTags, "").replace(hanSpacing, "").trim()
    val unquoted =
        if (clean.length >= 2 && quotePairs[clean.first()] == clean.last()) {
            val inner = clean.substring(1, clean.lastIndex)
            if (clean.first() !in inner && clean.last() !in inner) inner else clean
        } else {
            clean
        }
    val normalized =
        if (identifier) {
            unquoted
                .filterNot { it in "“”‘’" }
                .replace(adjacentQuotes, "")
                .replace('\u00a0', ' ')
                .replace(Regex("(?<=[^0-9])\\u202f"), " ")
        } else {
            unquoted
        }.trim()
    return if (identifier && shortNumeric.matches(normalized)) "" else normalized
}

internal fun normalizeExtractedType(raw: String): String? {
    val normalized = normalizeExtractedText(raw, identifier = true)
    if (invalidType.containsMatchIn(normalized)) return null
    val type =
        normalized
            .split(',')
            .firstOrNull { it.isNotBlank() }
            ?.trim()
            ?.replace(" ", "")
            ?.lowercase()
    return type?.takeUnless { it in reservedTypes }
}
