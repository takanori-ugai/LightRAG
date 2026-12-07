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
        val joined = fragments.joinToString(Constants.GRAPH_FIELD_SEP)
        val chat = model ?: return joined
        if (fragments.size < 2 || (fragments.size < threshold && tokenizer(joined).size <= maxDescriptionTokens)) {
            return joined
        }

        var descriptions = fragments
        while (true) {
            val prompt = render(type, name, descriptions)
            if (tokenizer(prompt).size <= contextSize) return chat.chat(prompt).trim().ifBlank { joined }

            val batches = mutableListOf<MutableList<String>>()
            for (description in descriptions) {
                val previous = batches.lastOrNull()
                if (previous != null && tokenizer(render(type, name, previous + description)).size <= contextSize) {
                    previous.add(description)
                } else {
                    batches.add(mutableListOf(description))
                }
            }

            // An oversized single fragment cannot be reduced without dropping context.
            if (batches.size == descriptions.size) return joined
            descriptions =
                batches.map { batch ->
                    if (batch.size == 1) {
                        batch.single()
                    } else {
                        chat.chat(render(type, name, batch)).trim().ifBlank { batch.joinToString(Constants.GRAPH_FIELD_SEP) }
                    }
                }
        }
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
            .replace("{description_list}", fragments.joinToString("\n") { Json.encodeToString(mapOf("description" to it)) })
}
