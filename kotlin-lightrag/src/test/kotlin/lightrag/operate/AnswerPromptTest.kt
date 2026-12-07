package lightrag.operate

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.StreamingChatModel
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler
import dev.langchain4j.model.output.FinishReason
import io.mockk.coEvery
import io.mockk.coVerify
import io.mockk.every
import io.mockk.mockk
import io.mockk.slot
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import lightrag.core.QueryParam
import lightrag.core.types.BaseKVStorage
import lightrag.core.types.BaseVectorStorage
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class AnswerPromptTest {
    private val history =
        listOf(
            mapOf("role" to "user", "content" to "Earlier question"),
            mapOf("role" to "assistant", "content" to "Earlier answer"),
        )

    @Test
    fun `escaped context placeholders remain literal in one-pass rendering`() {
        assertEquals(
            "{context_data} evidence {context_data}",
            renderQueryTemplate("{{context_data}} {context_data}", mapOf("context_data" to "evidence {context_data}")),
        )
    }

    @Test
    fun `KG streaming and synchronous paths use the same structured prompt without caching history`() =
        runBlocking {
            val chat = mockk<ChatModel>()
            val stream = mockk<StreamingChatModel>()
            val syncMessages = slot<List<ChatMessage>>()
            val streamMessages = slot<List<ChatMessage>>()
            every { chat.chat(capture(syncMessages)) } returns response("A grounded answer")
            every { stream.chat(capture(streamMessages), any<StreamingChatResponseHandler>()) } answers {
                val handler = secondArg<StreamingChatResponseHandler>()
                handler.onPartialResponse("___END___")
                handler.onPartialResponse(" continuation")
                handler.onCompleteResponse(response("___END___ continuation"))
            }

            val chunks = mockk<BaseVectorStorage>()
            coEvery { chunks.query("Follow-up?", any(), any()) } returns
                listOf(
                    mapOf("id" to "one", "content" to "Authoritative evidence", "file_path" to "source.txt"),
                )
            val cache = mockk<BaseKVStorage>()
            val processor =
                QueryProcessor(
                    mockk(),
                    mockk(relaxed = true),
                    mockk(),
                    mockk(),
                    chat,
                    cache,
                    mapOf("enable_llm_cache" to true, "enable_content_headings" to false, "user_prompt_prefix" to "Prefix "),
                    streamingChatModel = stream,
                )
            val param =
                QueryParam(
                    mode = "mix",
                    llKeywords = listOf("follow-up"),
                    conversationHistory = history,
                    userPrompt = "instruction",
                )
            val template = "Custom {{literal}} {user_prompt}\n{context_data}"
            val preview = assertNotNull(processor.kgQuery("Follow-up?", param.copy(onlyNeedPrompt = true), template, chunks))
            val sync = assertNotNull(processor.kgQuery("Follow-up?", param, template, chunks))
            val streamed = assertNotNull(processor.kgQuery("Follow-up?", param.copy(stream = true), template, chunks))
            assertEquals(listOf("___END___", " continuation"), streamed.responseIterator?.toList())
            assertEquals(syncMessages.captured, streamMessages.captured)
            val system = (syncMessages.captured.first() as SystemMessage).text()
            assertTrue(system.startsWith("Custom {{literal}} \n\nPrefix instruction"))
            assertEquals(previewAnswerPrompt(system, "Follow-up?"), preview.content)
            assertEquals(
                listOf(UserMessage("Earlier question"), AiMessage("Earlier answer"), UserMessage("Follow-up?")),
                syncMessages.captured.drop(1),
            )
            assertEquals("A grounded answer", sync.content)
            coVerify(exactly = 0) { cache.getById(any()) }
            coVerify(exactly = 0) { cache.upsert(any()) }
        }

    @Test
    fun `naive generation preserves history and caches neither conversational nor truncated answers`() =
        runBlocking {
            val chat = mockk<ChatModel>()
            val messages = slot<List<ChatMessage>>()
            val answer = "The user can inspect the model. ".repeat(30)
            every { chat.chat(capture(messages)) } returnsMany
                listOf(response(answer, FinishReason.STOP), response(answer, FinishReason.LENGTH))
            val chunks = mockk<BaseVectorStorage>(relaxed = true)
            coEvery { chunks.query("Next?", any(), any()) } returns listOf(mapOf("id" to "one", "content" to "Evidence"))
            val cache = mockk<BaseKVStorage>()
            val params =
                NaiveQueryParams(
                    query = "Next?",
                    chunksVdb = chunks,
                    queryParam = QueryParam(mode = "naive", conversationHistory = history),
                    globalConfig = mapOf("enable_llm_cache" to true),
                    hashingKv = cache,
                    chatModel = chat,
                    systemPrompt = "Answer in {response_type}.\n{content_data}",
                    tokenizer = { it.map(Char::code) },
                    decoder = { it.map(Int::toChar).joinToString("") },
                )
            assertEquals(answer, naiveQuery(params)?.content)
            assertEquals(
                listOf(UserMessage("Earlier question"), AiMessage("Earlier answer"), UserMessage("Next?")),
                messages.captured.drop(1),
            )
            coVerify(exactly = 0) { cache.getById(any()) }

            coEvery { cache.getById(any()) } returns null
            assertEquals(answer, naiveQuery(params.copy(queryParam = params.queryParam.copy(conversationHistory = emptyList())))?.content)
            coVerify(exactly = 1) { cache.getById(any()) }
            coVerify(exactly = 0) { cache.upsert(any()) }
        }

    private fun response(
        text: String,
        finishReason: FinishReason = FinishReason.STOP,
    ): ChatResponse =
        ChatResponse
            .builder()
            .aiMessage(AiMessage(text))
            .finishReason(finishReason)
            .build()
}
