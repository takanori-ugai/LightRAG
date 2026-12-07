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

        fun summarize(descriptions: List<String>): String =
            chat.chat(render(type, name, descriptions)).trim().ifBlank { descriptions.joinToString(Constants.GRAPH_FIELD_SEP) }

        var descriptions = fragments
        while (descriptions.size > 1) {
            val counts = descriptions.map { tokenizer(it).size }
            val total = counts.sum()
            if (total <= contextSize || descriptions.size <= 2) {
                return if (descriptions.size < threshold && total < maxDescriptionTokens) {
                    descriptions.joinToString(Constants.GRAPH_FIELD_SEP)
                } else {
                    summarize(descriptions)
                }
            }

            val batches = mutableListOf<List<String>>()
            var batch = mutableListOf<String>()
            var batchTokens = 0
            for ((index, description) in descriptions.withIndex()) {
                val tokens = counts[index]
                if (batch.isNotEmpty() && batchTokens + tokens > contextSize) {
                    if (batch.size == 1) {
                        // Pair oversized fragments so every reduction makes progress.
                        batch.add(description)
                        batches.add(batch)
                        batch = mutableListOf()
                        batchTokens = 0
                        continue
                    }
                    batches.add(batch)
                    batch = mutableListOf()
                    batchTokens = 0
                }
                batch.add(description)
                batchTokens += tokens
            }
            if (batch.isNotEmpty()) batches.add(batch)
            descriptions = batches.map { if (it.size == 1) it.single() else summarize(it) }
        }
        return descriptions.singleOrNull().orEmpty()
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

    private fun summaryLines(fragments: List<String>): String {
        val lines = mutableListOf<String>()
        var tokens = 0
        for (fragment in fragments) {
            val line = "{\"Description\": ${Json.encodeToString(fragment)}}"
            tokens += tokenizer(if (lines.isEmpty()) line else "\n$line").size
            if (tokens > contextSize) break
            lines.add(line)
        }
        return lines.joinToString("\n")
    }
}
