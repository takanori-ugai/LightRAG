package lightrag.operate

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.StreamingChatModel
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler
import dev.langchain4j.model.output.FinishReason
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

internal fun buildAnswerMessages(
    systemPrompt: String?,
    query: String,
    history: List<Map<String, String>>,
): List<ChatMessage> =
    buildList {
        if (!systemPrompt.isNullOrEmpty()) add(SystemMessage(systemPrompt))
        for (turn in history) {
            val content = requireNotNull(turn["content"]) { "Conversation messages require content" }
            add(
                when (turn["role"]) {
                    "system" -> SystemMessage(content)
                    "user" -> UserMessage(content)
                    "assistant" -> AiMessage(content)
                    else -> throw IllegalArgumentException("Conversation roles must be system, user, or assistant")
                },
            )
        }
        add(UserMessage(query))
    }

internal fun previewAnswerPrompt(
    systemPrompt: String,
    query: String,
): String = "$systemPrompt\n\n---User Query---\n\n$query"

internal fun stripEchoedPrompt(
    response: String,
    systemPrompt: String,
    query: String,
): String {
    if (systemPrompt.isEmpty()) return response
    val preview = previewAnswerPrompt(systemPrompt, query)
    val wrapped = "<system>$systemPrompt</system>"
    val echo =
        listOf(preview, wrapped, systemPrompt)
            .firstOrNull { response.length > it.length && response.startsWith(it) }
            ?: return response
    return response.removePrefix(echo).trimStart()
}

internal fun streamAnswer(
    model: StreamingChatModel,
    messages: List<ChatMessage>,
    onComplete: suspend (String) -> Unit = {},
): Flow<String> =
    flow {
        val tokens = Channel<String>(Channel.UNLIMITED)
        val end = CompletableDeferred<ChatResponse>()
        val text = StringBuilder()
        try {
            model.chat(
                messages,
                object : StreamingChatResponseHandler {
                    override fun onPartialResponse(partialResponse: String) {
                        tokens.trySend(partialResponse)
                    }

                    override fun onCompleteResponse(response: ChatResponse) {
                        end.complete(response)
                        tokens.close()
                    }

                    override fun onError(error: Throwable) {
                        tokens.close(error)
                    }
                },
            )
            for (token in tokens) {
                text.append(token)
                emit(token)
            }
            if (end.await().finishReason() != FinishReason.LENGTH) onComplete(text.toString())
        } finally {
            tokens.cancel()
            end.cancel()
        }
    }
