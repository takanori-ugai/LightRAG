package lightrag.api.routers

import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.StreamingChatModel
import io.github.oshai.kotlinlogging.KotlinLogging
import io.ktor.http.HttpStatusCode
import io.ktor.server.application.Application
import io.ktor.server.application.ApplicationCall
import io.ktor.server.application.call
import io.ktor.server.request.receive
import io.ktor.server.response.respond
import io.ktor.server.response.respondText
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.route
import io.ktor.server.routing.routing
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import lightrag.core.InvalidQueryInput
import lightrag.core.LightRAG
import lightrag.core.QueryParam
import lightrag.core.normalizedQueryInput
import lightrag.core.parseOllamaQuery
import lightrag.core.validateQueryRequestText
import lightrag.operate.buildAnswerMessages
import lightrag.operate.streamAnswer

private val logger = KotlinLogging.logger {}

/**
 * Represents the response for the Ollama version endpoint.
 * @property version The version of the Ollama API.
 */
@Serializable
data class OllamaVersionResponse(
    val version: String,
)

/**
 * Represents the response for the Ollama tags endpoint.
 * @property models A list of Ollama models.
 */
@Serializable
data class OllamaTagResponse(
    val models: List<OllamaModel>,
)

/**
 * Represents an Ollama model.
 * @property name The name of the model.
 * @property model The model identifier.
 * @property modifiedAt The last modification date of the model.
 * @property size The size of the model in bytes.
 * @property digest The digest of the model.
 * @property details The details of the model.
 */
@Serializable
data class OllamaModel(
    val name: String,
    val model: String,
    @SerialName("modified_at")
    val modifiedAt: String,
    val size: Long,
    val digest: String,
    val details: OllamaModelDetails,
)

/**
 * Represents the details of an Ollama model.
 * @property parentModel The parent model.
 * @property format The format of the model.
 * @property family The family of the model.
 * @property families The families of the model.
 * @property parameterSize The parameter size of the model.
 * @property quantizationLevel The quantization level of the model.
 */
@Serializable
data class OllamaModelDetails(
    @SerialName("parent_model")
    val parentModel: String,
    val format: String,
    val family: String,
    val families: List<String>,
    @SerialName("parameter_size")
    val parameterSize: String,
    @SerialName("quantization_level")
    val quantizationLevel: String,
)

/**
 * Represents the request for the Ollama generate endpoint.
 * @property model The model to use for generation.
 * @property prompt The prompt to generate from.
 * @property stream Whether to stream the response.
 */
@Serializable
data class OllamaGenerateRequest(
    val model: String,
    val prompt: String,
    val stream: Boolean = false,
    val system: String? = null,
)

/**
 * Represents the request for the Ollama chat endpoint.
 * @property model The model to use for chat.
 * @property messages The list of messages in the chat.
 * @property stream Whether to stream the response.
 */
@Serializable
data class OllamaChatRequest(
    val model: String,
    val messages: List<OllamaMessage>,
    val stream: Boolean = false,
    val system: String? = null,
)

/**
 * Represents a message in an Ollama chat.
 * @property role The role of the message sender (e.g., "user", "assistant").
 * @property content The content of the message.
 */
@Serializable
data class OllamaMessage(
    val role: String,
    val content: String,
)

/**
 * Configures the Ollama-compatible API routes for the Ktor application.
 *
 * @param rag The LightRAG instance used for retrieval modes.
 * @param chatModel The chat model used to power the API responses.
 */
fun Application.configureOllamaRoutes(
    rag: LightRAG,
    chatModel: ChatModel,
    streamingChatModel: StreamingChatModel? = chatModel as? StreamingChatModel,
) {
    logger.info {
        "Configuring Ollama-compatible routes with chat model ${chatModel::class.simpleName} and storage ${rag.storageManager::class.simpleName}"
    }
    routing {
        route("/api") {
            // Ollama API is prefixed with /api in python code as well when included in main app
            get("/version") {
                call.respond(OllamaVersionResponse("0.1.0"))
            }

            get("/tags") {
                call.respond(OllamaTagResponse(listOf()))
            }

            post("/generate") {
                val request = call.receive<OllamaGenerateRequest>()
                try {
                    validateQueryRequestText(request.prompt, request.system, emptyList())
                    normalizedQueryInput(request.prompt, "bypass")
                } catch (e: InvalidQueryInput) {
                    call.respondText(e.message.orEmpty(), status = HttpStatusCode.BadRequest)
                    return@post
                }
                val messages = buildAnswerMessages(request.system?.takeIf { it.isNotBlank() }, request.prompt, emptyList())
                call.respondWithModel(chatModel, streamingChatModel, request.stream, messages)
            }

            post("/chat") {
                val request = call.receive<OllamaChatRequest>()
                val last = request.messages.lastOrNull()
                if (last == null || last.role != "user" || last.content.isBlank()) {
                    call.respondText("The last message must be a non-blank user message", status = HttpStatusCode.BadRequest)
                    return@post
                }
                val history =
                    request.messages.dropLast(1).map {
                        mapOf("role" to it.role, "content" to it.content)
                    }
                val input = parseOllamaQuery(last.content)
                val direct = input.mode == "bypass" || (!request.stream && "\n<chat_history>\nUSER:" in input.query)
                val question =
                    try {
                        validateQueryRequestText(last.content, request.system, history)
                        normalizedQueryInput(input.query, if (direct) "bypass" else input.mode)
                    } catch (e: InvalidQueryInput) {
                        call.respondText(e.message.orEmpty(), status = HttpStatusCode.BadRequest)
                        return@post
                    }
                val system = request.system?.takeIf { it.isNotBlank() }
                if (direct) {
                    val instructions = listOfNotNull(system, input.userPrompt).joinToString("\n\n").ifBlank { null }
                    val messages = buildAnswerMessages(instructions, question, history)
                    call.respondWithModel(chatModel, streamingChatModel, request.stream, messages)
                } else {
                    val result =
                        rag.query(
                            question,
                            QueryParam(
                                mode = input.mode,
                                stream = request.stream,
                                onlyNeedContext = input.onlyNeedContext,
                                conversationHistory = history,
                                userPrompt = input.userPrompt,
                                topK = 60,
                            ),
                            systemPrompt =
                                system?.let {
                                    val rendered =
                                        lightrag.operate.renderQueryTemplate(
                                            it,
                                            mapOf("context_data" to "", "content_data" to ""),
                                        )
                                    val unescaped = lightrag.operate.renderQueryTemplate(it, emptyMap())
                                    val defaultTemplate =
                                        if (input.mode == "naive") {
                                            lightrag.utils.Prompts.NAIVE_RAG_RESPONSE
                                        } else {
                                            lightrag.utils.Prompts.RAG_RESPONSE
                                        }
                                    if (rendered != unescaped) it else "$defaultTemplate\n\n$it"
                                },
                        )
                    val tokens = result?.responseIterator
                    if (request.stream && tokens != null) {
                        call.respondTextWriter {
                            tokens.collect { token ->
                                write(token)
                                flush()
                            }
                        }
                    } else {
                        call.respond(mapOf("response" to (result?.content ?: "No response generated")))
                    }
                }
            }
        }
    }
}

private suspend fun ApplicationCall.respondWithModel(
    chatModel: ChatModel,
    streamingChatModel: StreamingChatModel?,
    stream: Boolean,
    messages: List<ChatMessage>,
) {
    if (stream && streamingChatModel != null) {
        respondTextWriter {
            streamAnswer(streamingChatModel, messages).collect { token ->
                write(token)
                flush()
            }
        }
    } else {
        respond(
            mapOf(
                "response" to
                    chatModel
                        .chat(messages)
                        .aiMessage()
                        ?.text()
                        .orEmpty(),
            ),
        )
    }
}
