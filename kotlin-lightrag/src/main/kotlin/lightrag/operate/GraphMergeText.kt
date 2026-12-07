package lightrag.operate

import dev.langchain4j.model.chat.ChatModel
import kotlinx.serialization.json.Json
import lightrag.core.Constants
import lightrag.utils.Prompts

internal class GraphMergeText(
    config: Map<String, Any?>,
    private val tokenizer: (String) -> List<Int>,
) {
    private val model = config["summary_model_func"] as? ChatModel ?: config["llm_model_func"] as? ChatModel
    private val language = config["language"] as? String ?: "English"
    private val threshold = (config["force_llm_summary_on_merge"] as? Number)?.toInt() ?: 8
    private val length = (config["summary_length_recommended"] as? Number)?.toInt() ?: 600
    private val maxDescriptionTokens = (config["summary_max_tokens"] as? Number)?.toInt() ?: 1200
    private val contextSize = (config["summary_context_size"] as? Number)?.toInt() ?: 12000

    suspend fun describe(
        type: String,
        name: String,
        fragments: List<String>,
    ): String {
        val chat = model ?: return fragments.joinToString(Constants.GRAPH_FIELD_SEP)

        var descriptions = fragments
        while (descriptions.size > 1) {
            val total = descriptions.sumOf { tokenizer(it).size }
            if (descriptions.size < threshold && total < maxDescriptionTokens) break

            val prompts = batchPrompts(type, name, descriptions)
            if (prompts.all { (_, prompt) -> prompt == null }) break
            descriptions =
                prompts.map { (items, prompt) ->
                    prompt?.let { chat.chat(it).trim() }.orEmpty().ifBlank { items.joinToString(Constants.GRAPH_FIELD_SEP) }
                }
        }
        return descriptions.joinToString(Constants.GRAPH_FIELD_SEP)
    }

    private fun batchPrompts(
        type: String,
        name: String,
        descriptions: List<String>,
    ): List<Pair<List<String>, String?>> {
        val completePrompt = render(type, name, descriptions)
        if (tokenizer(completePrompt).size <= contextSize) return listOf(descriptions to completePrompt)

        val batches = mutableListOf<Pair<List<String>, String?>>()
        var batch = listOf(descriptions.first())
        var prompt: String? = null
        for (description in descriptions.drop(1)) {
            val next = batch + description
            val rendered = render(type, name, next)
            if (tokenizer(rendered).size > contextSize) {
                batches.add(batch to prompt)
                batch = listOf(description)
                prompt = null
            } else {
                batch = next
                prompt = rendered
            }
        }
        batches.add(batch to prompt)
        return batches
    }

    private val embeddingLimit = (config["embedding_token_limit"] as? Number)?.toInt() ?: 0

    fun forEmbedding(text: String): String {
        if (embeddingLimit <= 0 || tokenizer(text).size <= embeddingLimit) return text
        check(text.isNotEmpty())
        val first = text.offsetByCodePoints(0, 1)
        require(tokenizer(text.substring(0, first)).size <= embeddingLimit) {
            "The embedding token limit is too small to encode the first code point"
        }
        var low = 1
        var high = text.codePointCount(0, text.length) - 1
        while (low < high) {
            val middle = low + (high - low + 1) / 2
            val candidate = text.substring(0, text.offsetByCodePoints(0, middle))
            if (tokenizer(candidate).size <= embeddingLimit) low = middle else high = middle - 1
        }
        return text.substring(0, text.offsetByCodePoints(0, low))
    }

    private fun render(
        type: String,
        name: String,
        fragments: List<String>,
    ): String =
        Prompts.SUMMARIZE_ENTITY_DESCRIPTIONS
            .replace("{description_type}", type)
            .replace("{summary_length}", length.toString())
            .replace("{language}", language)
            .replace("{description_name}", name)
            .replace("{description_list}", summaryLines(fragments))

    private fun summaryLines(fragments: List<String>): String =
        fragments.joinToString("\n") { "{\"Description\": ${Json.encodeToString(it)}}" }
}
