package lightrag.operate

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.EncodingType
import com.knuddels.jtokkit.api.IntArrayList
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import lightrag.core.QueryParam
import java.io.IOException
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.time.Duration

fun interface ChunkReranker {
    suspend fun rerank(
        query: String,
        documents: List<String>,
    ): List<RerankScore>

    suspend fun rerank(
        query: String,
        documents: List<String>,
        topN: Int,
    ): List<RerankScore> = rerank(query, documents)
}

@Serializable
data class RerankScore(
    val index: Int,
    @SerialName("relevance_score") val score: Double,
)

enum class RerankBinding(
    internal val defaultModel: String,
    internal val defaultEndpoint: String,
    internal val apiKeyEnv: String,
) {
    COHERE("rerank-v3.5", "https://api.cohere.com/v2/rerank", "COHERE_API_KEY"),
    JINA("jina-reranker-v2-base-multilingual", "https://api.jina.ai/v1/rerank", "JINA_API_KEY"),
    ALIYUN(
        "gte-rerank-v2",
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
        "DASHSCOPE_API_KEY",
    ),
}

/** HTTP reranker for Cohere-compatible, Jina and Aliyun request formats. */
class HttpChunkReranker(
    private val endpoint: URI,
    private val model: String,
    private val apiKey: String? = null,
    private val client: HttpClient = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build(),
    private val binding: RerankBinding = RerankBinding.COHERE,
    private val maxTokensPerDocument: Int? = null,
    private val timeout: Duration = Duration.ofSeconds(30),
    maxConcurrentRequests: Int = 4,
) : ChunkReranker {
    init {
        require(endpoint.scheme in setOf("http", "https") && endpoint.host != null) {
            "The rerank endpoint must be an absolute HTTP or HTTPS URL"
        }
        require(maxTokensPerDocument == null || maxTokensPerDocument > 0)
        require(timeout.toMillis() > 0) { "RERANK_TIMEOUT must be positive" }
        require(maxConcurrentRequests > 0) { "MAX_ASYNC_RERANK must be positive" }
    }

    private val permits = Semaphore(maxConcurrentRequests)

    override suspend fun rerank(
        query: String,
        documents: List<String>,
    ): List<RerankScore> = rerank(query, documents, documents.size)

    override suspend fun rerank(
        query: String,
        documents: List<String>,
        topN: Int,
    ): List<RerankScore> {
        if (documents.isEmpty() || topN <= 0) return emptyList()
        return permits.withPermit {
            withTimeoutOrNull(timeout.toMillis()) { rank(query, documents, topN) }
                ?: throw IOException("Reranking exceeded its request timeout")
        }
    }

    private suspend fun rank(
        query: String,
        documents: List<String>,
        topN: Int,
    ): List<RerankScore> {
        val windows = maxTokensPerDocument?.let { splitRerankDocuments(documents, it) }
        val texts = windows?.map { it.text } ?: documents
        val input =
            buildJsonObject {
                put("query", query)
                put("documents", buildJsonArray { texts.forEach { add(it) } })
            }
        val parameters =
            buildJsonObject {
                if (windows == null) put("top_n", topN.coerceAtMost(documents.size))
                if (binding != RerankBinding.COHERE) put("return_documents", false)
            }
        val payload =
            buildJsonObject {
                put("model", model)
                if (binding == RerankBinding.ALIYUN) {
                    put("input", input)
                    put("parameters", parameters)
                } else {
                    input.forEach { (key, value) -> put(key, value) }
                    parameters.forEach { (key, value) -> put(key, value) }
                }
            }
        val request =
            HttpRequest
                .newBuilder(endpoint)
                .timeout(timeout)
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(payload.toString()))
        if (!apiKey.isNullOrBlank()) request.header("Authorization", "Bearer $apiKey")

        val body = Json.parseToJsonElement(send(request.build())) as? JsonObject ?: return emptyList()
        val resultObject = if (binding == RerankBinding.ALIYUN) body["output"] as? JsonObject else body
        val rows = resultObject?.get("results") as? JsonArray ?: return emptyList()
        val scores =
            rows.mapNotNull { row ->
                val objectRow = row as? JsonObject ?: return@mapNotNull null
                val index =
                    (objectRow["index"] as? JsonPrimitive)
                        ?.takeUnless { it.isString }
                        ?.content
                        ?.toIntOrNull()
                        ?.takeIf { it in texts.indices } ?: return@mapNotNull null
                val score =
                    (objectRow["relevance_score"] as? JsonPrimitive)
                        ?.content
                        ?.toDoubleOrNull()
                        ?.takeIf { it.isFinite() } ?: return@mapNotNull null
                RerankScore(index, score)
            }
        if (rows.size != scores.size) logger.warn { "Ignored ${rows.size - scores.size} invalid rerank results" }
        if (windows == null) return scores

        return scores
            .groupBy { windows[it.index].documentIndex }
            .map { (index, entries) -> RerankScore(index, entries.maxOf { it.score }) }
            .sortedWith(compareByDescending<RerankScore> { it.score }.thenBy { it.index })
            .take(topN)
    }

    private suspend fun send(request: HttpRequest): String {
        for (attempt in 1..3) {
            val response =
                try {
                    runInterruptible(Dispatchers.IO) { client.send(request, HttpResponse.BodyHandlers.ofString()) }
                } catch (e: IOException) {
                    if (attempt == 3) throw e
                    delay(4000)
                    continue
                }
            val status = response.statusCode()
            if (status in 200..299) return response.body()
            check(attempt < 3 && (status == 408 || status == 429 || status in 500..599)) {
                "Reranking returned HTTP $status"
            }
            delay(4000)
        }
        error("Reranking request did not complete")
    }
}

private val logger = KotlinLogging.logger {}
private val rerankEncoding by lazy { Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.O200K_BASE) }

private data class RerankWindow(
    val documentIndex: Int,
    val text: String,
)

private fun splitRerankDocuments(
    documents: List<String>,
    limit: Int,
): List<RerankWindow> =
    buildList {
        val overlap = if (32 < limit) 32 else limit / 2
        documents.forEachIndexed { index, text ->
            val tokens = rerankEncoding.encodeOrdinary(text)
            if (tokens.size() <= limit) {
                add(RerankWindow(index, text))
            } else {
                var start = 0
                while (start < tokens.size()) {
                    val end = start + minOf(limit, tokens.size() - start)
                    val window = IntArrayList()
                    for (i in start until end) window.add(tokens.get(i))
                    add(RerankWindow(index, rerankEncoding.decode(window)))
                    if (end == tokens.size()) break
                    start = end - overlap
                }
            }
        }
    }

internal fun configuredReranker(env: Map<String, String>): ChunkReranker? {
    fun setting(key: String): String? = env[key]?.trim()?.takeIf { it.isNotEmpty() }
    val host = setting("RERANK_BINDING_HOST")
    val binding =
        when (val name = setting("RERANK_BINDING")?.lowercase()) {
            "null" -> return null
            null -> if (host == null) return null else RerankBinding.COHERE
            "cohere" -> RerankBinding.COHERE
            "jina" -> RerankBinding.JINA
            "aliyun" -> RerankBinding.ALIYUN
            else -> throw IllegalArgumentException("Unsupported RERANK_BINDING: $name")
        }
    val limit =
        if (binding == RerankBinding.COHERE) {
            val raw = setting("RERANK_MAX_TOKENS_PER_DOC") ?: "4096"
            val tokens = raw.toIntOrNull()
            require(tokens != null && tokens >= 1) { "RERANK_MAX_TOKENS_PER_DOC must be an integer >= 1" }
            tokens.takeIf { setting("RERANK_ENABLE_CHUNKING").equals("true", ignoreCase = true) }
        } else {
            null
        }
    val maxConcurrent = (setting("MAX_ASYNC_RERANK") ?: setting("MAX_ASYNC_LLM") ?: setting("MAX_ASYNC") ?: "4").toInt()
    val timeout = Duration.ofSeconds((setting("RERANK_TIMEOUT") ?: "30").toLong())
    return HttpChunkReranker(
        URI.create(host ?: binding.defaultEndpoint),
        setting("RERANK_MODEL") ?: binding.defaultModel,
        setting("RERANK_BINDING_API_KEY") ?: setting(binding.apiKeyEnv),
        binding = binding,
        maxTokensPerDocument = limit,
        timeout = timeout,
        maxConcurrentRequests = maxConcurrent,
    )
}

internal suspend fun rerankChunks(
    query: String,
    chunks: List<Map<String, Any?>>,
    param: QueryParam,
    config: Map<String, Any?>,
): List<Map<String, Any?>> {
    if (chunks.isEmpty()) return chunks
    val limit = param.chunkTopK.takeIf { it > 0 } ?: chunks.size
    if (!param.enableRerank || query.isBlank()) return chunks.take(limit)
    val minimum = (config["min_rerank_score"] as? Number)?.toDouble() ?: 0.5
    val reranker = (config["rerank_model_func"] ?: config["rerank_func"]) as? ChunkReranker
    val ranked =
        if (reranker == null) {
            return chunks.take(limit)
        } else {
            try {
                val documents =
                    chunks.map { chunk ->
                        sequenceOf("content", "text", "chunk_content", "document")
                            .mapNotNull { chunk[it] as? String }
                            .firstOrNull { it.isNotEmpty() } ?: chunk.toString()
                    }
                val scores =
                    reranker
                        .rerank(query, documents, limit)
                        .filter { it.index in chunks.indices && it.score.isFinite() }
                if (scores.isEmpty()) {
                    logger.warn { "Reranker returned no usable results; using retrieval order" }
                    return chunks.take(limit)
                } else {
                    scores.distinctBy { it.index }.map { chunks[it.index] + ("rerank_score" to it.score) }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                logger.warn { "Reranking failed (${e.javaClass.simpleName}); using retrieval order" }
                return chunks.take(limit)
            }
        }
    return ranked
        .asSequence()
        .filter { minimum <= 0 || ((it["rerank_score"] as? Number)?.toDouble() ?: 1.0) >= minimum }
        .take(limit)
        .toList()
}
