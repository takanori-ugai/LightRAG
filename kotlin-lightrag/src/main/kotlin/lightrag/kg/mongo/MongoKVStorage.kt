package lightrag.kg.mongo

import com.mongodb.client.model.Filters
import com.mongodb.client.model.Projections
import com.mongodb.client.model.UpdateOneModel
import com.mongodb.client.model.UpdateOptions
import com.mongodb.kotlin.client.coroutine.MongoClient
import com.mongodb.kotlin.client.coroutine.MongoCollection
import dev.langchain4j.model.embedding.EmbeddingModel
import kotlinx.coroutines.flow.firstOrNull
import kotlinx.coroutines.flow.toList
import lightrag.core.types.BaseKVStorage
import org.bson.Document

/** MongoDB rows are keyed by _id and writes are immediately visible to other clients. */
open class MongoKVStorage(
    override val namespace: String,
    override val workspace: String,
    override val globalConfig: Map<String, Any?>,
    override val embeddingFunc: EmbeddingModel,
) : BaseKVStorage {
    private var client: MongoClient? = null
    protected val collectionName = mongoCollectionName(workspace, namespace)
    protected lateinit var collection: MongoCollection<Document>
        private set

    override suspend fun initialize() {
        val connection = openMongoClient(globalConfig)
        client = connection
        try {
            val database = mongoDatabase(connection, globalConfig)
            collection = database.getCollection<Document>(collectionName)
            database.runCommand(Document("ping", 1))
            initializeIndexes()
        } catch (failure: Throwable) {
            finalize()
            throw failure
        }
    }

    protected open suspend fun initializeIndexes() {}

    override suspend fun finalize() {
        client?.close()
        client = null
    }

    override suspend fun indexDoneCallback() {}

    override suspend fun getById(id: String): Map<String, Any>? = collection.find(Filters.eq("_id", id)).firstOrNull()?.toStorageMap()

    override suspend fun getByIds(ids: List<String>): List<Map<String, Any>> {
        val rows = collection.findIds(ids).associateBy { it.getString("_id") }
        return ids.mapNotNull { rows[it]?.toStorageMap() }
    }

    override suspend fun filterKeys(keys: Set<String>): Set<String> {
        if (keys.isEmpty()) return emptySet()
        val existing =
            collection.find(Filters.`in`("_id", keys)).projection(Projections.include("_id")).toList()
        return keys - existing.map { it.getString("_id") }.toSet()
    }

    override suspend fun upsert(data: Map<String, Map<String, Any>>) {
        collection.upsertRows(data)
    }

    override suspend fun delete(ids: List<String>) {
        collection.deleteIds(ids)
    }

    override suspend fun isEmpty(): Boolean = collection.find().projection(Projections.include("_id")).firstOrNull() == null

    override suspend fun drop(): Map<String, String> = collection.clearRows()
}

internal fun mongoCollectionName(
    workspace: String,
    namespace: String,
): String {
    val effectiveWorkspace = System.getenv("MONGODB_WORKSPACE")?.takeIf { it.isNotBlank() } ?: workspace
    return if (effectiveWorkspace.isEmpty()) namespace else "${effectiveWorkspace}_$namespace"
}

internal fun openMongoClient(config: Map<String, Any?>): MongoClient =
    MongoClient.create(config["mongo_uri"] as? String ?: System.getenv("MONGO_URI") ?: "mongodb://localhost:27017/")

internal fun mongoDatabase(
    client: MongoClient,
    config: Map<String, Any?>,
) = client.getDatabase(config["mongo_database"] as? String ?: System.getenv("MONGO_DATABASE") ?: "LightRAG")

internal fun Document.toStorageMap(): Map<String, Any> =
    entries.mapNotNull { (key, value) -> value?.let { key to it } }.toMap() + ("id" to getString("_id"))

internal suspend fun MongoCollection<Document>.findIds(ids: List<String>): List<Document> =
    if (ids.isEmpty()) emptyList() else find(Filters.`in`("_id", ids)).toList()

internal suspend fun MongoCollection<Document>.deleteIds(ids: List<String>) {
    if (ids.isNotEmpty()) deleteMany(Filters.`in`("_id", ids))
}

internal suspend fun MongoCollection<Document>.upsertRows(
    data: Map<String, Map<String, Any>>,
    defaults: Map<String, Any> = emptyMap(),
) {
    if (data.isEmpty()) return
    bulkWrite(
        data.map { (id, fields) ->
            val values = fields - "_id" - "id"
            val onInsert = defaults - values.keys
            val update = Document("\$setOnInsert", Document(onInsert + ("_id" to id)))
            if (values.isNotEmpty()) update["\$set"] = Document(values)
            UpdateOneModel(Filters.eq("_id", id), update, UpdateOptions().upsert(true))
        },
    )
}

internal suspend fun MongoCollection<Document>.clearRows(): Map<String, String> {
    deleteMany(Document())
    return mapOf("status" to "success", "message" to "data dropped")
}
