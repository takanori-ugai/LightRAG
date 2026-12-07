package lightrag.operate

import dev.langchain4j.data.embedding.Embedding
import dev.langchain4j.data.segment.TextSegment
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.StreamingChatModel
import dev.langchain4j.model.embedding.EmbeddingModel
import dev.langchain4j.model.output.FinishReason
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.serialization.Required
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import lightrag.core.CacheData
import lightrag.core.QueryParam
import lightrag.core.QueryParamCache
import lightrag.core.QueryResult
import lightrag.core.types.BaseGraphStorage
import lightrag.core.types.BaseKVStorage
import lightrag.core.types.BaseVectorStorage
import lightrag.utils.Prompts
import lightrag.utils.computeMd5

private val logger = KotlinLogging.logger {}

/**
 * The result of a context retrieval operation.
 * @property contextStr The context string.
 * @property rawData The raw data of the context.
 */
data class ContextResult(
    val contextStr: String,
    val rawData: Map<String, Any?>?,
    val systemPrompt: String = "",
    val budgetExceeded: Boolean = false,
)

/**
 * The result of a keywords extraction operation.
 * @property highLevelKeywords A list of high-level keywords.
 * @property lowLevelKeywords A list of low-level keywords.
 */
@Serializable
data class KeywordsExtractionResult(
    @SerialName("highLevelKeywords")
    val highLevelKeywords: List<String> = emptyList(),
    @SerialName("lowLevelKeywords")
    val lowLevelKeywords: List<String> = emptyList(),
)

/**
 * An extracted entity.
 * @property name The name of the entity.
 * @property type The type of the entity.
 * @property description A description of the entity.
 */
@Serializable
data class ExtractedEntity(
    val name: String = "",
    val type: String = "",
    val description: String = "",
)

/**
 * An extracted relation.
 * @property source The source entity of the relation.
 * @property target The target entity of the relation.
 * @property keywords Keywords associated with the relation.
 * @property description A description of the relation.
 */
@Serializable
data class ExtractedRelation(
    val source: String = "",
    val target: String = "",
    val keywords: String = "",
    val description: String = "",
)

/**
 * The result of an extraction operation.
 * @property entities A list of extracted entities.
 * @property relations A list of extracted relations.
 */
@Serializable
data class ExtractionResult(
    @Required val entities: List<ExtractedEntity> = emptyList(),
    @Required val relations: List<ExtractedRelation> = emptyList(),
)

/**
 * The result of getting node data.
 * @property nodeDatas A list of node data maps.
 * @property useRelations A list of relation data maps.
 */
data class GetNodeDataResult(
    val nodeDatas: List<Map<String, Any>>,
    val useRelations: List<Map<String, Any>>,
)

/**
 * The result of getting edge data.
 * @property edgeDatas A list of edge data maps.
 * @property useEntities A list of entity data maps.
 */
data class GetEdgeDataResult(
    val edgeDatas: List<Map<String, Any>>,
    val useEntities: List<Map<String, Any>>,
)

/**
 * The result of a knowledge graph search.
 * @property finalEntities A list of final entities.
 * @property finalRelations A list of final relations.
 * @property vectorChunks A list of vector chunks.
 */
data class PerformKgSearchResult(
    val finalEntities: List<Map<String, Any>>,
    val finalRelations: List<Map<String, Any>>,
    val vectorChunks: List<Map<String, Any>>,
    val queryEmbedding: List<Float>? = null,
)

/**
 * Coordinates query execution across knowledge graph, vector stores, and text chunks, applying keyword extraction and caching.
 */
class QueryProcessor(
    private val knowledgeGraphInst: BaseGraphStorage,
    private val entitiesVdb: BaseVectorStorage,
    private val relationshipsVdb: BaseVectorStorage,
    private val textChunksDb: BaseKVStorage,
    private val chatModel: ChatModel,
    private val hashingKv: BaseKVStorage?,
    private val globalConfig: Map<String, Any?>,
    private val tokenizer: ((String) -> List<Int>)? = null,
    private val streamingChatModel: StreamingChatModel? = null,
) {
    private val keywordExpansion = QueryKeywords(chatModel, hashingKv, globalConfig)

    /**
     * Executes a knowledge-graph-aware query, optionally streaming responses, and returns the generated result.
     * @param query raw user query
     * @param queryParam tuning parameters for the query/search pipeline
     * @param systemPrompt optional system prompt override
     * @param chunksVdb optional chunk vector store (used for mix mode)
     */
    suspend fun kgQuery(
        query: String,
        queryParam: QueryParam,
        systemPrompt: String? = null,
        chunksVdb: BaseVectorStorage? = null,
    ): QueryResult? {
        val earlyResult = handleEmptyQuery(query)
        if (earlyResult != null) return earlyResult

        val snapshot = queryParam.copy(conversationHistory = queryParam.conversationHistory.map { it.toMap() })
        val (hlKeywords, llKeywords) = keywordExpansion.resolve(query, snapshot)
        if (hlKeywords.isEmpty() && llKeywords.isEmpty() && query.codePointCount(0, query.length) >= 50 &&
            (queryParam.mode != "mix" || chunksVdb == null)
        ) {
            return QueryResult(content = Prompts.FAIL_RESPONSE)
        }
        val effectiveParam = applyKeywordsToQueryParam(query, snapshot, hlKeywords, llKeywords)

        val contextResult = getContextStrForQuery(query, effectiveParam, chunksVdb, systemPrompt)
        if (contextResult.budgetExceeded) return QueryResult(content = QUERY_BUDGET_EXCEEDED)
        if (contextResult.contextStr.isEmpty()) return QueryResult(content = Prompts.FAIL_RESPONSE)
        val sysPrompt = contextResult.systemPrompt
        if (effectiveParam.onlyNeedPrompt) {
            return QueryResult(
                content = previewAnswerPrompt(sysPrompt, query),
                rawData = contextResult.rawData,
            )
        }
        if (effectiveParam.onlyNeedContext) return QueryResult(content = contextResult.contextStr, rawData = contextResult.rawData)

        val cacheKeys = buildCacheKeys(effectiveParam, query, sysPrompt)
        if (effectiveParam.conversationHistory.isEmpty()) {
            val cached = readCachedResponse(cacheKeys.argsHash, contextResult.rawData)
            if (cached != null) return cached
        }

        val response =
            if (effectiveParam.stream) {
                handleStreamingResponse(query, effectiveParam, sysPrompt, cacheKeys)
            } else {
                handleNonStreamingResponse(query, effectiveParam, sysPrompt, cacheKeys)
            }
        return response?.copy(rawData = contextResult.rawData) ?: response
    }

    private fun handleEmptyQuery(query: String): QueryResult? =
        if (query.isBlank()) {
            QueryResult(content = Prompts.FAIL_RESPONSE)
        } else {
            null
        }

    private fun applyKeywordsToQueryParam(
        query: String,
        queryParam: QueryParam,
        hlKeywords: List<String>,
        llKeywords: List<String>,
    ): QueryParam {
        var resolvedLlKeywords = llKeywords
        if (llKeywords.isEmpty() && queryParam.mode in listOf("local", "hybrid", "mix")) {
            logger.warn { "low_level_keywords is empty" }
        }
        if (hlKeywords.isEmpty() && queryParam.mode in listOf("global", "hybrid", "mix")) {
            logger.warn { "high_level_keywords is empty" }
        }
        if (hlKeywords.isEmpty() && llKeywords.isEmpty() && query.codePointCount(0, query.length) < 50) {
            logger.warn { "Both keyword lists are empty; falling back to original query text" }
            resolvedLlKeywords = listOf(query)
        }
        return queryParam.copy(hlKeywords = hlKeywords, llKeywords = resolvedLlKeywords)
    }

    private fun buildSystemPrompt(
        systemPrompt: String?,
        queryParam: QueryParam,
        contextStr: String,
    ): String {
        val template =
            systemPrompt?.takeIf { it.isNotEmpty() }
                ?: (globalConfig["system_prompt_template"] as? String)?.takeIf { it.isNotEmpty() }
                ?: Prompts.RAG_RESPONSE
        return renderQuerySystemPrompt(template, queryParam, globalConfig, contextStr)
    }

    private data class CacheKeys(
        val argsHash: String,
        val hlKeywordsStr: String,
        val llKeywordsStr: String,
    )

    private fun buildCacheKeys(
        queryParam: QueryParam,
        query: String,
        systemPrompt: String,
    ): CacheKeys {
        val hlKeywordsStr = queryParam.hlKeywords.joinToString(", ")
        val llKeywordsStr = queryParam.llKeywords.joinToString(", ")
        val cacheSeed =
            listOf(
                queryParam.mode,
                query,
                queryParam.responseType ?: "",
                queryParam.topK.toString(),
                queryParam.chunkTopK.toString(),
                queryParam.maxEntityTokens.toString(),
                queryParam.maxRelationTokens.toString(),
                queryParam.maxTotalTokens.toString(),
                hlKeywordsStr,
                llKeywordsStr,
                queryParam.userPrompt ?: "",
                queryParam.enableRerank.toString(),
                computeMd5(systemPrompt),
            ).joinToString("|")
        val argsHash = "kg_query_cache_${computeMd5(cacheSeed)}"
        return CacheKeys(argsHash, hlKeywordsStr, llKeywordsStr)
    }

    private suspend fun readCachedResponse(
        argsHash: String,
        rawData: Map<String, Any?>?,
    ): QueryResult? {
        if (hashingKv == null || globalConfig["enable_llm_cache"] as? Boolean != true) return null
        val cachedContent = hashingKv.getById(argsHash)?.get("content") as? String
        return cachedContent?.let {
            logger.info { " == LLM cache == Query cache hit, using cached response as query result" }
            QueryResult(content = it, rawData = rawData)
        }
    }

    private suspend fun handleStreamingResponse(
        query: String,
        queryParam: QueryParam,
        sysPrompt: String,
        cacheKeys: CacheKeys,
    ): QueryResult? {
        val streamingModel = streamingChatModel ?: chatModel as? StreamingChatModel
        if (streamingModel == null) {
            logger.error { "Streaming is requested but the model does not support it." }
            return null
        }
        val messages = buildAnswerMessages(sysPrompt, query, queryParam.conversationHistory)
        val response =
            streamAnswer(streamingModel, messages) { content ->
                saveQueryCache(cacheKeys, content, query, queryParam)
            }
        return QueryResult(responseIterator = response, isStreaming = true)
    }

    private suspend fun handleNonStreamingResponse(
        query: String,
        queryParam: QueryParam,
        sysPrompt: String,
        cacheKeys: CacheKeys,
    ): QueryResult {
        val messages = buildAnswerMessages(sysPrompt, query, queryParam.conversationHistory)
        val response =
            try {
                chatModel.chat(messages)
            } catch (e: IllegalStateException) {
                logger.error(e) { "Illegal state generating response in kgQuery" }
                return QueryResult(content = "Error generating response.")
            } catch (e: IllegalArgumentException) {
                logger.error(e) { "Invalid input generating response in kgQuery" }
                return QueryResult(content = "Error generating response.")
            }
        val text = stripEchoedPrompt(response.aiMessage()?.text().orEmpty(), sysPrompt, query)
        if (response.finishReason() != FinishReason.LENGTH) saveQueryCache(cacheKeys, text, query, queryParam)
        return QueryResult(content = text)
    }

    private suspend fun saveQueryCache(
        cacheKeys: CacheKeys,
        content: String,
        query: String,
        queryParam: QueryParam,
    ) {
        if (queryParam.conversationHistory.isNotEmpty()) return
        if (hashingKv == null || globalConfig["enable_llm_cache"] as? Boolean != true) return
        val queryParamDict =
            QueryParamCache(
                mode = queryParam.mode,
                responseType = queryParam.responseType,
                topK = queryParam.topK,
                chunkTopK = queryParam.chunkTopK,
                maxEntityTokens = queryParam.maxEntityTokens,
                maxRelationTokens = queryParam.maxRelationTokens,
                maxTotalTokens = queryParam.maxTotalTokens,
                hlKeywords = cacheKeys.hlKeywordsStr,
                llKeywords = cacheKeys.llKeywordsStr,
                userPrompt = queryParam.userPrompt ?: "",
                enableRerank = queryParam.enableRerank,
            )
        saveToCache(
            hashingKv,
            CacheData(
                argsHash = cacheKeys.argsHash,
                content = content,
                prompt = query,
                mode = queryParam.mode,
                cacheType = "query",
                queryParam = queryParamDict,
            ),
        )
    }

    private suspend fun getContextStrForQuery(
        query: String,
        queryParam: QueryParam,
        chunksVdb: BaseVectorStorage?,
        systemPrompt: String?,
    ): ContextResult {
        val searchResult = performKgSearch(query, queryParam, chunksVdb)
        var entities = fitPrefix(searchResult.finalEntities, queryParam.maxEntityTokens, ::buildEntitiesStr)
        var relations = fitPrefix(searchResult.finalRelations, queryParam.maxRelationTokens, ::buildRelationsStr)
        val availableTokens = queryParam.maxTotalTokens.toLong() - countFixedQueryTokens(query, queryParam.conversationHistory, tokenizer)

        fun graphOnlyPrompt(): String =
            buildSystemPrompt(systemPrompt, queryParam, renderContext(buildEntitiesStr(entities), buildRelationsStr(relations), "", ""))

        if (tokenizer != null) {
            while (tokenizer(graphOnlyPrompt()).size > availableTokens) {
                when {
                    relations.isNotEmpty() -> relations = relations.dropLast(1)
                    entities.isNotEmpty() -> entities = entities.dropLast(1)
                    else -> return ContextResult("", null, budgetExceeded = true)
                }
            }
        }

        val chunkPickMethod = (globalConfig["kg_chunk_pick_method"] as? String)?.uppercase() ?: "VECTOR"
        val relatedLimit = (globalConfig["related_chunk_number"] as? Number)?.toInt() ?: 5
        val queryEmbedding by lazy {
            searchResult.queryEmbedding?.let { Embedding.from(it.toFloatArray()) }
                ?: requireNotNull(chunksVdb).embeddingFunc.embed(query).content()
        }
        val entityChunks =
            selectGraphChunks(entities, emptySet(), relatedLimit, chunkPickMethod, chunksVdb, "entity") {
                queryEmbedding
            }
        val relationChunks =
            selectGraphChunks(
                relations,
                entityChunks.mapNotNull(::chunkId).toSet(),
                relatedLimit,
                chunkPickMethod,
                chunksVdb,
                "relation",
            ) { queryEmbedding }
        val allChunks =
            interleave(searchResult.vectorChunks, entityChunks, relationChunks)
                .mapNotNull { chunk ->
                    val id = chunkId(chunk)
                    if (id == null || chunk["content"] !is String) null else chunk + ("chunk_id" to id)
                }.distinctBy(::chunkId)
        val annotated = attachContextHeadings(allChunks, globalConfig, textChunksDb, tokenizer)
        val rankedChunks = rerankChunks(query, annotated, queryParam, globalConfig)
        val entitiesText = buildEntitiesStr(entities)
        val relationsText = buildRelationsStr(relations)
        val rendered =
            fitQueryContext(
                rankedChunks,
                query,
                queryParam.maxTotalTokens,
                tokenizer,
                history = queryParam.conversationHistory,
                renderContext = { rows, references -> renderContext(entitiesText, relationsText, rows, references) },
                renderPrompt = { context -> buildSystemPrompt(systemPrompt, queryParam, context) },
            ) ?: return ContextResult("", null, budgetExceeded = true)
        if (entities.isEmpty() && relations.isEmpty() && rendered.chunks.isEmpty()) {
            return ContextResult("", null)
        }

        val rawData =
            convertToJsonFormat(
                entities,
                relations,
                rendered.chunks,
                rendered.references,
                queryParam.mode,
                metadata =
                    mapOf(
                        "keywords" to mapOf("high_level" to queryParam.hlKeywords, "low_level" to queryParam.llKeywords),
                        "processing_info" to
                            mapOf(
                                "total_entities_found" to searchResult.finalEntities.size,
                                "total_relations_found" to searchResult.finalRelations.size,
                                "final_entities_count" to entities.size,
                                "final_relations_count" to relations.size,
                                "total_chunks_merged" to allChunks.size,
                                "entities_after_truncation" to entities.size,
                                "relations_after_truncation" to relations.size,
                                "merged_chunks_count" to allChunks.size,
                                "final_chunks_count" to rendered.chunks.size,
                            ),
                    ),
            )
        return ContextResult(contextStr = rendered.context, rawData = rawData, systemPrompt = rendered.prompt)
    }

    private fun <T> fitPrefix(
        records: List<T>,
        maxTokens: Int,
        render: (List<T>) -> String,
    ): List<T> {
        val countTokens = tokenizer ?: return records
        for (size in records.size downTo 1) {
            val prefix = records.subList(0, size)
            if (countTokens(render(prefix)).size <= maxTokens) return prefix
        }
        return emptyList()
    }

    private fun renderContext(
        entities: String,
        relations: String,
        rows: String,
        references: String,
    ): String =
        renderQueryTemplate(
            Prompts.KG_QUERY_CONTEXT,
            mapOf(
                "entities_str" to entities,
                "relations_str" to relations,
                "text_chunks_str" to rows,
                "reference_list_str" to references,
            ),
        )

    private fun buildEntitiesStr(entities: List<Map<String, Any>>): String =
        entities.joinToString("\n") { entity ->
            Json.encodeToString(
                mapOf(
                    "entity" to entity["entity_name"].toString(),
                    "type" to (entity["entity_type"] ?: "UNKNOWN").toString(),
                    "description" to (entity["description"] ?: entity["content"] ?: "").toString(),
                ),
            )
        }

    private fun buildRelationsStr(relations: List<Map<String, Any>>): String =
        relations.joinToString("\n") { relation ->
            Json.encodeToString(
                mapOf(
                    "entity1" to relation["src_id"].toString(),
                    "entity2" to relation["tgt_id"].toString(),
                    "description" to (relation["description"] ?: "").toString(),
                ),
            )
        }

    private fun chunkId(chunk: Map<String, Any>): String? =
        (chunk["chunk_id"] as? String)?.takeIf { it.isNotEmpty() } ?: chunk["id"] as? String

    private suspend fun performKgSearch(
        query: String,
        queryParam: QueryParam,
        chunksVdb: BaseVectorStorage?,
    ): PerformKgSearchResult =
        coroutineScope {
            val localQuery =
                queryParam.llKeywords.joinToString(", ").takeIf {
                    it.isNotBlank() && (queryParam.mode != "global" || queryParam.hlKeywords.isEmpty())
                }
            val globalQuery =
                queryParam.hlKeywords.joinToString(", ").takeIf {
                    it.isNotBlank() && (queryParam.mode != "local" || queryParam.llKeywords.isEmpty())
                }
            val embeddings = embedSearchTerms(listOfNotNull(query.takeIf { chunksVdb != null }, localQuery, globalQuery))
            val localSearch =
                async {
                    localQuery?.let { getNodeData(it, queryParam, embeddings[it]) }
                        ?: GetNodeDataResult(emptyList(), emptyList())
                }
            val globalSearch =
                async {
                    globalQuery?.let { getEdgeData(it, queryParam, embeddings[it]) }
                        ?: GetEdgeDataResult(emptyList(), emptyList())
                }
            val vectorSearch =
                async {
                    if (queryParam.mode == "mix" && chunksVdb != null) {
                        chunksVdb.query(query, queryParam.effectiveChunkTopK(), embeddings[query])
                    } else {
                        emptyList()
                    }
                }

            val (localEntities, localRelations) = localSearch.await()
            val (globalRelations, globalEntities) = globalSearch.await()
            val finalEntities = interleave(localEntities, globalEntities).distinctBy { it["entity_name"] }
            val finalRelations = interleave(localRelations, globalRelations).distinctBy { it["src_id"] to it["tgt_id"] }
            PerformKgSearchResult(finalEntities, finalRelations, vectorSearch.await(), embeddings[query])
        }

    private fun embedSearchTerms(terms: List<String>): Map<String, List<Float>> {
        val embedding = globalConfig["embedding_func"] as? EmbeddingModel ?: return emptyMap()
        val distinct = terms.distinct()
        if (distinct.isEmpty()) return emptyMap()
        return try {
            val vectors = embedding.embedAll(distinct.map(TextSegment::from)).content()
            check(vectors.size == distinct.size) { "Unexpected number of search embeddings" }
            distinct.zip(vectors.map { it.vector().toList() }).toMap()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            logger.warn { "Could not batch search embeddings (${e.javaClass.simpleName}); using storage embeddings" }
            emptyMap()
        }
    }

    private suspend fun getNodeData(
        query: String,
        queryParam: QueryParam,
        embedding: List<Float>?,
    ): GetNodeDataResult {
        logger.info {
            "Query nodes: $query (top_k:${queryParam.topK}, cosine:${entitiesVdb.cosineBetterThanThreshold})"
        }
        val results = entitiesVdb.query(query, queryParam.topK, embedding)
        if (results.isEmpty()) {
            return GetNodeDataResult(emptyList(), emptyList())
        }
        val nodeIds = results.mapNotNull { it["entity_name"] as? String }
        val (nodesDict, degreesDict) =
            coroutineScope {
                val records = async { knowledgeGraphInst.getNodesBatch(nodeIds) }
                val degrees = async { knowledgeGraphInst.nodeDegreesBatch(nodeIds) }
                records.await() to degrees.await()
            }

        val nodeDatas =
            results.mapNotNull { r ->
                val nodeId = r["entity_name"] as? String
                if (nodeId != null) {
                    nodesDict[nodeId]?.let { n ->
                        val mutableN = n.toMutableMap()
                        mutableN["entity_name"] = nodeId
                        mutableN["rank"] = degreesDict[nodeId]?.toString() ?: "0"
                        mutableN["created_at"] = r["created_at"]?.toString() ?: n["created_at"].orEmpty()
                        mutableN
                    }
                } else {
                    null
                }
            }

        val useRelations = findMostRelatedEdgesFromEntities(nodeDatas)
        logger.info { "Local query: ${nodeDatas.size} entities, ${useRelations.size} relations" }
        return GetNodeDataResult(nodeDatas, useRelations)
    }

    private suspend fun getEdgeData(
        keywords: String,
        queryParam: QueryParam,
        embedding: List<Float>?,
    ): GetEdgeDataResult {
        logger.info {
            "Query edges: $keywords (top_k:${queryParam.topK}, cosine:${relationshipsVdb.cosineBetterThanThreshold})"
        }
        val results = relationshipsVdb.query(keywords, queryParam.topK, embedding)
        if (results.isEmpty()) {
            return GetEdgeDataResult(emptyList(), emptyList())
        }

        val indexedEdges =
            results
                .mapNotNull { hit ->
                    val source = hit["src_id"] as? String ?: return@mapNotNull null
                    val target = hit["tgt_id"] as? String ?: return@mapNotNull null
                    val pair = if (source <= target) source to target else target to source
                    pair to hit
                }.distinctBy { it.first }
        val pairs = indexedEdges.map { (pair, _) -> mapOf("src" to pair.first, "tgt" to pair.second) }
        val stored = knowledgeGraphInst.getEdgesBatch(pairs)

        val edgeDatas =
            indexedEdges.mapNotNull { (pair, hit) ->
                val properties = stored[pair] ?: return@mapNotNull null
                properties +
                    mapOf(
                        "src_id" to pair.first,
                        "tgt_id" to pair.second,
                        "weight" to (properties["weight"]?.toDoubleOrNull() ?: 1.0),
                        "created_at" to (properties["created_at"] ?: hit["created_at"] ?: ""),
                    )
            }

        val useEntities = findMostRelatedEntitiesFromRelationships(edgeDatas)
        logger.info { "Global query: ${useEntities.size} entities, ${edgeDatas.size} relations" }
        return GetEdgeDataResult(edgeDatas, useEntities)
    }

    private suspend fun findMostRelatedEdgesFromEntities(nodeDatas: List<Map<String, Any>>): List<Map<String, Any>> {
        val nodeNames = nodeDatas.mapNotNull { it["entity_name"] as? String }
        val batchEdgesDict = knowledgeGraphInst.getNodesEdgesBatch(nodeNames)

        val allEdges = mutableSetOf<Pair<String, String>>()
        for (nodeName in nodeNames) {
            val thisEdges = batchEdgesDict[nodeName] ?: emptyList()
            for (edge in thisEdges) {
                val sortedEdge = if (edge.first < edge.second) edge else edge.second to edge.first
                allEdges.add(sortedEdge)
            }
        }

        val edgePairs = allEdges.map { mapOf("src" to it.first, "tgt" to it.second) }
        val (edgeDataDict, edgeDegreesDict) =
            coroutineScope {
                val records = async { knowledgeGraphInst.getEdgesBatch(edgePairs) }
                val degrees = async { knowledgeGraphInst.edgeDegreesBatch(allEdges.toList()) }
                records.await() to degrees.await()
            }

        val allEdgesData = mutableListOf<Map<String, Any>>()
        for (pair in allEdges) {
            val edgeProps = edgeDataDict[pair]
            if (edgeProps != null) {
                val weight = edgeProps["weight"]?.toDoubleOrNull() ?: 1.0
                val combined = mutableMapOf<String, Any>()
                combined.putAll(edgeProps)
                combined["src_id"] = pair.first
                combined["tgt_id"] = pair.second
                combined["rank"] = edgeDegreesDict[pair] ?: 0
                combined["weight"] = weight
                allEdgesData.add(combined)
            }
        }

        return allEdgesData.sortedWith(
            compareByDescending<Map<String, Any>> {
                (it["rank"] as? Number)?.toInt() ?: 0
            }.thenByDescending {
                (it["weight"] as? Number)?.toDouble() ?: 0.0
            },
        )
    }

    private suspend fun findMostRelatedEntitiesFromRelationships(edgeDatas: List<Map<String, Any>>): List<Map<String, Any>> {
        val entityNames = mutableSetOf<String>()
        for (edge in edgeDatas) {
            (edge["src_id"] as? String)?.let { entityNames.add(it) }
            (edge["tgt_id"] as? String)?.let { entityNames.add(it) }
        }

        val nodesDict = knowledgeGraphInst.getNodesBatch(entityNames.toList())

        val nodeDatas = mutableListOf<Map<String, Any>>()
        for (entityName in entityNames) {
            val node = nodesDict[entityName]
            if (node != null) {
                val combined = mutableMapOf<String, Any>()
                combined.putAll(node)
                combined["entity_name"] = entityName
                nodeDatas.add(combined)
            }
        }
        return nodeDatas
    }

    private suspend fun selectGraphChunks(
        records: List<Map<String, Any>>,
        excluded: Set<String>,
        limit: Int,
        method: String,
        vectors: BaseVectorStorage?,
        sourceType: String,
        queryEmbedding: () -> Embedding,
    ): List<Map<String, Any>> {
        if (limit <= 0) return emptyList()
        val groups = graphChunkGroups(records, excluded)
        if (groups.isEmpty()) return emptyList()
        val ranked =
            if (method == "VECTOR" && vectors != null) {
                selectBySimilarity(groups, limit, vectors, queryEmbedding)
            } else {
                emptyList()
            }
        val ids = ranked.ifEmpty { selectByWeight(groups, limit) }
        return ids.mapNotNull { id ->
            val chunk = textChunksDb.getById(id) ?: return@mapNotNull null
            if (chunk["content"] is String) chunk + mapOf("chunk_id" to id, "source_type" to sourceType) else null
        }
    }
}

private fun <T> interleave(vararg sources: List<T>): List<T> =
    buildList {
        repeat(sources.maxOf { it.size }) { index ->
            for (source in sources) {
                if (index < source.size) add(source[index])
            }
        }
    }
