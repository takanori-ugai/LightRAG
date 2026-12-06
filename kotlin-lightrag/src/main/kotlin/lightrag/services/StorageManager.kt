package lightrag.services

import dev.langchain4j.model.embedding.EmbeddingModel
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import lightrag.core.AddonConfig
import lightrag.core.types.BaseGraphStorage
import lightrag.core.types.BaseKVStorage
import lightrag.core.types.BaseVectorStorage
import lightrag.core.types.DocStatusStorage
import lightrag.core.types.StorageNameSpace
import lightrag.kg.json.JsonDocStatusStorage
import lightrag.kg.json.JsonKVStorage
import lightrag.kg.memory.InMemoryGraphStorage
import lightrag.kg.memory.InMemoryVectorStorage
import lightrag.kg.mongo.MongoGraphStorage
import lightrag.kg.neo4j.Neo4jDocStatusStorage
import lightrag.kg.neo4j.Neo4jEmbeddingStoreVectorStorage
import lightrag.kg.neo4j.Neo4jGraphStorage
import lightrag.kg.neo4j.Neo4jKVStorage
import lightrag.kg.neo4j.Neo4jVectorStorage
import java.io.File

/**
 * Central factory/wrapper that builds and exposes the configured storage implementations (KV, vector, and graph).
 * Supports overriding storage backends via configuration for demos and production use.
 */
class StorageManager(
    workingDir: String,
    private val embeddingModel: EmbeddingModel,
    docStatusStorageOverride: DocStatusStorage? = null,
    fullDocsStorageOverride: BaseKVStorage? = null,
    textChunksStorageOverride: BaseKVStorage? = null,
    fullEntitiesStorageOverride: BaseKVStorage? = null,
    fullRelationsStorageOverride: BaseKVStorage? = null,
    graphStorageName: String = "InMemoryGraphStorage",
    vectorStorageName: String = "InMemoryVectorStorage",
    addonConfig: AddonConfig = AddonConfig(),
    globalConfig: Map<String, Any?>,
    workspace: String = "",
    private val kvStorageName: String = "JsonKVStorage",
    docStatusStorageName: String = "JsonDocStatusStorage",
    enableLlmCache: Boolean = false,
    cacheOverride: BaseKVStorage? = null,
) {
    internal val documentWriteLock = Mutex()

    init {
        require(workspace.isEmpty() || workspace.matches(Regex("[A-Za-z][A-Za-z0-9_]*"))) {
            "Workspace must start with a letter and contain only letters, digits, and underscores"
        }
    }

    private val backendWorkspace = workspace.ifEmpty { "default" }
    private val storageDir = if (workspace.isEmpty()) File(workingDir) else File(workingDir, workspace)
    private val settings = globalConfig + ("working_dir" to storageDir.path) +
        if (workspace.isEmpty()) emptyMap() else mapOf("workspace" to workspace)
    private val fileSettings = mapOf("working_dir" to storageDir.path)

    private fun createKv(namespace: String): BaseKVStorage = when (kvStorageName) {
        "JsonKVStorage" -> JsonKVStorage(namespace, backendWorkspace, fileSettings, embeddingModel)
        "Neo4jKVStorage" -> Neo4jKVStorage(namespace, backendWorkspace, settings, embeddingModel)
        else -> throw IllegalArgumentException("Unknown KV storage: $kvStorageName")
    }

    val docStatusStorage: DocStatusStorage = docStatusStorageOverride ?: when (docStatusStorageName) {
        "JsonDocStatusStorage" -> JsonDocStatusStorage("doc_status", backendWorkspace, fileSettings, embeddingModel)
        "Neo4jDocStatusStorage" -> Neo4jDocStatusStorage("doc_status", backendWorkspace, settings, embeddingModel)
        else -> throw IllegalArgumentException("Unknown document-status storage: $docStatusStorageName")
    }
    val fullDocs: BaseKVStorage = fullDocsStorageOverride ?: createKv("full_docs")
    val textChunks: BaseKVStorage = textChunksStorageOverride ?: createKv("text_chunks")
    val fullEntities: BaseKVStorage = fullEntitiesStorageOverride ?: createKv("full_entities")
    val fullRelations: BaseKVStorage = fullRelationsStorageOverride ?: createKv("full_relations")
    val llmCache: BaseKVStorage? = cacheOverride ?: if (enableLlmCache) createKv("llm_response_cache") else null

    private fun createVectorStorage(
        namespace: String,
        vectorStorageName: String,
        globalConfig: Map<String, Any?>,
        embeddingModel: EmbeddingModel,
        addonConfig: AddonConfig,
    ): BaseVectorStorage =
        when (vectorStorageName) {
            "Neo4jEmbeddingStoreVectorStorage", "Neo4jEmbeddingStore" -> {
                Neo4jEmbeddingStoreVectorStorage(
                    namespace = namespace,
                    workspace = backendWorkspace,
                    globalConfig = globalConfig,
                    embeddingFunc = embeddingModel,
                    cosineThreshold = addonConfig.cosineBetterThreshold,
                )
            }

            "Neo4jVectorStorage" -> {
                Neo4jVectorStorage(
                    namespace = namespace,
                    workspace = backendWorkspace,
                    globalConfig = globalConfig,
                    embeddingFunc = embeddingModel,
                    cosineThreshold = addonConfig.cosineBetterThreshold,
                )
            }

            "InMemoryVectorStorage" -> {
                InMemoryVectorStorage(
                    namespace = namespace,
                    workspace = backendWorkspace,
                    embeddingFunc = embeddingModel,
                    globalConfig = globalConfig,
                    cosineThreshold = addonConfig.cosineBetterThreshold,
                )
            }

            else -> throw IllegalArgumentException("Unknown vector storage: $vectorStorageName")
        }

    /**

     * The vector storage for chunks.

     */

    val chunksVdb: BaseVectorStorage = createVectorStorage("chunks_vdb", vectorStorageName, settings, embeddingModel, addonConfig)

    /**

     * The vector storage for entities.

     */

    val entitiesVdb: BaseVectorStorage = createVectorStorage("entities_vdb", vectorStorageName, settings, embeddingModel, addonConfig)

    /**

     * The vector storage for relationships.

     */

    val relationshipsVdb: BaseVectorStorage =
        createVectorStorage("relationships_vdb", vectorStorageName, settings, embeddingModel, addonConfig)

    /**

     * The graph storage for the chunk-entity-relation graph.

     */

    val chunkEntityRelationGraph: BaseGraphStorage = when (graphStorageName) {
        "MongoGraphStorage" -> MongoGraphStorage("chunk_entity_relation_graph", settings, embeddingModel)
        "Neo4jGraphStorage" -> Neo4jGraphStorage("chunk_entity_relation_graph", settings, embeddingModel)
        "InMemoryGraphStorage" -> InMemoryGraphStorage(
            "chunk_entity_relation_graph",
            backendWorkspace,
            fileSettings,
            embeddingModel,
        )
        else -> throw IllegalArgumentException("Unknown graph storage: $graphStorageName")
    }

    /**

     * The key-value storage.

     */

    val kvStorage: BaseKVStorage = textChunks

    /**

     * The vector storage.

     */

    val vectorStorage: BaseVectorStorage = entitiesVdb

    /**

     * The graph storage.

     */

    val graphStorage: BaseGraphStorage = chunkEntityRelationGraph

    private val storages: List<StorageNameSpace> = listOfNotNull(
        fullDocs, textChunks, fullEntities, fullRelations, chunkEntityRelationGraph,
        chunksVdb, entitiesVdb, relationshipsVdb, docStatusStorage, llmCache,
    ).distinct()

    suspend fun initialize() {
        storages.forEach { it.initialize() }
    }

    suspend fun persist() {
        storages.forEach { it.indexDoneCallback() }
    }

    suspend fun close() = documentWriteLock.withLock {
        var failure = runCatching { persist() }.exceptionOrNull()
        for (storage in storages.asReversed()) {
            val closeError = runCatching { storage.finalize() }.exceptionOrNull() ?: continue
            if (failure == null) failure = closeError else failure.addSuppressed(closeError)
        }
        failure?.let { throw it }
        Unit
    }

    suspend fun drop(): Map<String, Map<String, String>> = documentWriteLock.withLock {
        mapOf(
            "doc_status" to docStatusStorage.drop(),
            "full_docs" to fullDocs.drop(),
            "text_chunks" to textChunks.drop(),
            "full_entities" to fullEntities.drop(),
            "full_relations" to fullRelations.drop(),
            "graph" to chunkEntityRelationGraph.drop(),
            "chunks_vdb" to chunksVdb.drop(),
            "entities_vdb" to entitiesVdb.drop(),
            "relationships_vdb" to relationshipsVdb.drop(),
        ) + (llmCache?.let { mapOf("llm_response_cache" to it.drop()) } ?: emptyMap())
    }
}
