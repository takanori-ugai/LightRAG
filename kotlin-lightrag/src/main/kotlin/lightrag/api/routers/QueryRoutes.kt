package lightrag.api.routers

import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.server.application.Application
import io.ktor.server.application.call
import io.ktor.server.request.receive
import io.ktor.server.response.respond
import io.ktor.server.response.respondText
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.post
import io.ktor.server.routing.route
import io.ktor.server.routing.routing
import kotlinx.coroutines.flow.collect
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import lightrag.core.InvalidQueryInput
import lightrag.core.LightRAG
import lightrag.core.QueryParam
import lightrag.core.defaultRerankEnabled
import lightrag.core.normalizedQueryInput
import lightrag.core.validateQueryRequestText

/**
 * Represents the request body for a query.
 * @property query The query string.
 * @property mode The query mode (e.g., "mix").
 * @property onlyNeedContext Whether to return only the context.
 * @property responseType The desired response type.
 * @property topK The number of top results to return.
 * @property maxTokenForTextUnit The maximum number of tokens for a text unit.
 */
@Serializable
data class QueryRequest(
    val query: String,
    val mode: String = "mix",
    @SerialName("only_need_context")
    val onlyNeedContext: Boolean? = null,
    @SerialName("response_type")
    val responseType: String? = null,
    @SerialName("top_k")
    val topK: Int? = null,
    @SerialName("max_token_for_text_unit")
    val maxTokenForTextUnit: Int? = null,
    @SerialName("high_level_keywords")
    val highLevelKeywords: List<String>? = null,
    @SerialName("chunk_top_k") val chunkTopK: Int? = null,
    @SerialName("enable_rerank") val enableRerank: Boolean = defaultRerankEnabled,
    @SerialName("low_level_keywords")
    val lowLevelKeywords: List<String>? = null,
    @SerialName("only_need_prompt") val onlyNeedPrompt: Boolean = false,
    @SerialName("max_entity_tokens") val maxEntityTokens: Int = 6000,
    @SerialName("max_relation_tokens") val maxRelationTokens: Int = 8000,
    @SerialName("max_total_tokens") val maxTotalTokens: Int = 30000,
    @SerialName("user_prompt") val userPrompt: String? = null,
    @SerialName("conversation_history") val conversationHistory: List<Map<String, String>>? = null,
    @SerialName("disable_user_prompt_prefix") val disableUserPromptPrefix: Boolean = false,
    @SerialName("include_references") val includeReferences: Boolean = false,
    @SerialName("hl_keywords") val hlKeywords: List<String>? = null,
    @SerialName("ll_keywords") val llKeywords: List<String>? = null,
)

/**
 * Represents the response to a query.
 * @property response The response string.
 */
@Serializable
data class QueryResponse(
    val response: String,
    val references: List<Map<String, String>>? = null,
)

private fun QueryRequest.toQueryParam(stream: Boolean): QueryParam =
    QueryParam(
        mode = mode,
        onlyNeedContext = onlyNeedContext ?: false,
        onlyNeedPrompt = onlyNeedPrompt,
        responseType = responseType,
        topK = topK ?: 40,
        chunkTopK = chunkTopK ?: 20,
        maxEntityTokens = maxEntityTokens,
        maxRelationTokens = maxRelationTokens,
        maxTotalTokens = maxTotalTokens,
        userPrompt = userPrompt,
        conversationHistory = conversationHistory.orEmpty(),
        disableUserPromptPrefix = disableUserPromptPrefix,
        includeReferences = includeReferences,
        enableRerank = enableRerank,
        hlKeywords = (hlKeywords ?: highLevelKeywords).orEmpty(),
        llKeywords = (llKeywords ?: lowLevelKeywords).orEmpty(),
        stream = stream,
    )

private fun QueryRequest.validatedQuery(): String {
    validateQueryRequestText(query, userPrompt, conversationHistory.orEmpty())
    for (keywords in listOf((hlKeywords ?: highLevelKeywords).orEmpty(), (llKeywords ?: lowLevelKeywords).orEmpty())) {
        if (keywords.size > 64 || keywords.any { it.codePointCount(0, it.length) > 512 }) {
            throw InvalidQueryInput("Each keyword list allows 64 values of at most 512 characters each.")
        }
    }
    if (listOfNotNull(topK, chunkTopK).any { it !in 1..1000 }) {
        throw InvalidQueryInput("top_k and chunk_top_k must be between 1 and 1000.")
    }
    if (listOf(maxEntityTokens, maxRelationTokens, maxTotalTokens).any { it !in 1..1_000_000 }) {
        throw InvalidQueryInput("Query token limits must be between 1 and 1000000.")
    }
    if (responseType != null && (responseType.isEmpty() || responseType.codePointCount(0, responseType.length) > 256)) {
        throw InvalidQueryInput("response_type must contain between 1 and 256 characters.")
    }
    return normalizedQueryInput(query, mode)
}

/**
 * Configures the query-related routes for the Ktor application.
 *
 * This function sets up endpoints for handling standard and streaming queries.
 *
 * @param rag The LightRAG instance to be used for query operations.
 */
fun Application.configureQueryRoutes(rag: LightRAG) {
    routing {
        route("/query") {
            post {
                val request = call.receive<QueryRequest>()
                val question =
                    try {
                        request.validatedQuery()
                    } catch (e: InvalidQueryInput) {
                        call.respond(HttpStatusCode.UnprocessableEntity, mapOf("detail" to e.message.orEmpty()))
                        return@post
                    }

                val result = rag.query(question, request.toQueryParam(stream = false))
                call.respond(
                    QueryResponse(
                        result?.content ?: "No result generated.",
                        if (request.includeReferences) result?.referenceList.orEmpty() else null,
                    ),
                )
            }

            post("/stream") {
                val request = call.receive<QueryRequest>()
                val question =
                    try {
                        request.validatedQuery()
                    } catch (e: InvalidQueryInput) {
                        call.respond(HttpStatusCode.UnprocessableEntity, mapOf("detail" to e.message.orEmpty()))
                        return@post
                    }
                val result = rag.query(question, request.toQueryParam(stream = true))
                when {
                    result == null -> {
                        call.respondText("Query failed", status = HttpStatusCode.InternalServerError)
                    }

                    result.isStreaming && result.responseIterator != null -> {
                        call.respondTextWriter(ContentType.Text.Plain) {
                            result.responseIterator.collect { token ->
                                write(token)
                                flush()
                            }
                        }
                    }

                    else -> {
                        call.respond(
                            QueryResponse(
                                result.content ?: "No result generated.",
                                if (request.includeReferences) result.referenceList else null,
                            ),
                        )
                    }
                }
            }
        }
    }
}
