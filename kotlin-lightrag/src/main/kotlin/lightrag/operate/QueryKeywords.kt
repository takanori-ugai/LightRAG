package lightrag.operate

import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.request.ResponseFormat
import dev.langchain4j.model.output.FinishReason
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import lightrag.core.QueryParam
import lightrag.core.types.BaseKVStorage
import lightrag.utils.Prompts
import lightrag.utils.cleanModelJson
import lightrag.utils.computeMd5
import lightrag.utils.parseStrictJson
import lightrag.utils.repairModelJson

private val logger = KotlinLogging.logger {}
private val keywordSeparators = Regex("[,;\\n]+")

@OptIn(ExperimentalSerializationApi::class)
private val keywordJson = Json { allowTrailingComma = true }

internal class QueryKeywords(
    private val model: ChatModel,
    private val cache: BaseKVStorage?,
    private val config: Map<String, Any?>,
) {
    suspend fun resolve(
        query: String,
        param: QueryParam,
    ): Pair<List<String>, List<String>> {
        val explicit = param.hlKeywords.cleanedKeywords() to param.llKeywords.cleanedKeywords()
        if (explicit.first.isNotEmpty() || explicit.second.isNotEmpty()) return explicit

        val language = config["language"] as? String ?: "English"
        val examples = config["keyword_examples"] as? String ?: Prompts.KEYWORDS_EXTRACTION_EXAMPLES.joinToString("\n")
        val prompt =
            renderQueryTemplate(
                Prompts.KEYWORD_EXPANSION_PROMPT,
                mapOf(
                    "query" to query,
                    "language" to language,
                    "examples" to examples,
                ),
            )
        val extractor = config["keyword_model_func"] as? ChatModel ?: model
        val identity =
            config["keyword_model_id"] as? String
                ?: runCatching { extractor.defaultRequestParameters().modelName() }.getOrNull()
                ?: extractor.javaClass.name
        val key = "keywords_${computeMd5(Json.encodeToString(listOf(param.mode, identity, prompt)))}"
        val enabledCache = cache?.takeIf { config["enable_llm_cache"] == true }
        val cached = (enabledCache?.getById(key)?.get("content") as? String)?.let(::parseKeywordResponse)
        if (cached != null && (cached.first.isNotEmpty() || cached.second.isNotEmpty())) return cached

        val response =
            try {
                extractor.chat(
                    ChatRequest
                        .builder()
                        .messages(UserMessage(prompt))
                        .responseFormat(ResponseFormat.JSON)
                        .build(),
                )
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: IllegalStateException) {
                logger.warn(e) { "Keyword extraction failed; continuing without keywords" }
                return fallbackKeywords(query, param.mode)
            } catch (e: IllegalArgumentException) {
                logger.warn(e) { "Keyword extraction failed; continuing without keywords" }
                return fallbackKeywords(query, param.mode)
            }
        val text = cleanModelJson(response.aiMessage()?.text().orEmpty())
        val keywords =
            decodeKeywords(text) ?: run {
                logger.warn { "Keyword extraction returned no readable keyword object" }
                emptyList<String>() to emptyList()
            }
        if (enabledCache != null && response.finishReason() != FinishReason.LENGTH &&
            (keywords.first.isNotEmpty() || keywords.second.isNotEmpty())
        ) {
            val content =
                buildJsonObject {
                    put("high_level_keywords", buildJsonArray { keywords.first.forEach { add(it) } })
                    put("low_level_keywords", buildJsonArray { keywords.second.forEach { add(it) } })
                }
            try {
                enabledCache.upsert(mapOf(key to mapOf("content" to content.toString(), "cache_type" to "keywords", "mode" to param.mode)))
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                logger.warn(e) { "Could not cache extracted keywords" }
            }
        }
        return keywords
    }

    private fun fallbackKeywords(
        query: String,
        mode: String,
    ): Pair<List<String>, List<String>> =
        when (mode) {
            "global" -> listOf(query) to emptyList()
            "hybrid" -> listOf(query) to listOf(query)
            "mix" -> emptyList<String>() to emptyList()
            else -> emptyList<String>() to listOf(query)
        }

    private fun decodeKeywords(text: String): Pair<List<String>, List<String>>? {
        if (text.isEmpty()) return null
        val parsed = parseStrictJson(text)
        if (parsed != null) return keywordFields(parsed)
        return keywordFields(repairModelJson(text)) ?: parseKeywordResponse(text)
    }
}

private fun List<String>.cleanedKeywords(): List<String> = map(String::trim).filter(String::isNotEmpty).distinct()

internal fun parseKeywordResponse(response: String): Pair<List<String>, List<String>>? {
    val text = cleanModelJson(response)
    var start = -1
    var depth = 0
    var inString = false
    var escaped = false
    for ((index, character) in text.withIndex()) {
        if (depth == 0) {
            if (character == '{') {
                depth = 1
                start = index
            }
            continue
        }
        if (inString) {
            if (escaped) {
                escaped = false
            } else if (character == '\\') {
                escaped = true
            } else if (character == '"') {
                inString = false
            }
        } else {
            when (character) {
                '"' -> {
                    inString = true
                }

                '{' -> {
                    depth++
                }

                '}' -> {
                    depth--
                    if (depth != 0) continue
                    val data =
                        try {
                            keywordJson.parseToJsonElement(text.substring(start, index + 1)) as? JsonObject
                        } catch (_: SerializationException) {
                            null
                        } ?: continue
                    keywordFields(data)?.let { return it }
                }
            }
        }
    }
    return null
}

private fun keywordFields(value: Any?): Pair<List<String>, List<String>>? {
    val obj = value as? JsonObject ?: return null
    val high = obj["high_level_keywords"] ?: obj["highLevelKeywords"]
    val low = obj["low_level_keywords"] ?: obj["lowLevelKeywords"]
    if (high == null && low == null) return null
    return normalizedKeywords(high) to normalizedKeywords(low)
}

private fun normalizedKeywords(value: Any?): List<String> =
    when (value) {
        is JsonArray -> value.mapNotNull { (it as? JsonPrimitive)?.takeIf(JsonPrimitive::isString)?.content }
        is JsonPrimitive -> if (value.isString) value.content.split(keywordSeparators) else emptyList()
        else -> emptyList()
    }.cleanedKeywords()
