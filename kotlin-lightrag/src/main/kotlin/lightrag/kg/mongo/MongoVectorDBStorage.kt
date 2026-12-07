package lightrag.kg.mongo

import com.mongodb.MongoCommandException
import com.mongodb.client.model.Filters
import com.mongodb.client.model.Indexes
import com.mongodb.client.model.SearchIndexModel
import com.mongodb.client.model.SearchIndexType
import com.mongodb.kotlin.client.coroutine.MongoClient
import com.mongodb.kotlin.client.coroutine.MongoCollection
import dev.langchain4j.model.embedding.EmbeddingModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.firstOrNull
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.withContext
import lightrag.core.types.BaseVectorStorage
import org.bson.Document

class MongoVectorDBStorage(
    override val namespace: String,
    override val workspace: String,
    override val globalConfig: Map<String, Any?>,
    override val embeddingFunc: EmbeddingModel,
    override val cosineBetterThanThreshold: Double = 0.2,
) : BaseVectorStorage {
    override val metaFields: Set<String> = emptySet()
    private var client: MongoClient? = null
    private val collectionName = mongoCollectionName(workspace, namespace, "vector")
    private lateinit var collection: MongoCollection<Document>
    private var dimension = 0

    override suspend fun initialize() {
        val connection = openMongoClient(globalConfig)
        client = connection
        try {
            dimension = withContext(Dispatchers.IO) { embeddingFunc.dimension() }
            require(dimension > 0) { "Embedding dimension must be positive" }
            val database = mongoDatabase(connection, globalConfig)
            database.requireLegacyMigration(collectionName, legacyMongoCollectionName(workspace, namespace))
            collection = database.getCollection<Document>(collectionName)
            try {
                database.createCollection(collectionName)
            } catch (failure: MongoCommandException) {
                if (failure.errorCode != 48) throw failure // NamespaceExists
            }
            when (namespace) {
                "entities_vdb" -> {
                    collection.createIndex(Indexes.ascending("entity_name"))
                }

                "relationships_vdb" -> {
                    collection.createIndex(Indexes.ascending("src_id"))
                    collection.createIndex(Indexes.ascending("tgt_id"))
                }
            }
            val index = findIndex()
            if (index == null) {
                val field =
                    Document("type", "vector")
                        .append("path", "vector")
                        .append("numDimensions", dimension)
                        .append("similarity", "cosine")
                val definition = Document("fields", listOf(field))
                try {
                    collection
                        .createSearchIndexes(
                            listOf(SearchIndexModel(INDEX_NAME, definition, SearchIndexType.vectorSearch())),
                        ).toList()
                } catch (failure: MongoCommandException) {
                    // Another process may have created the index since the read.
                    val concurrentIndex = findIndex() ?: throw failure
                    validateIndex(concurrentIndex)
                }
            } else {
                validateIndex(index)
            }
        } catch (failure: Throwable) {
            finalize()
            throw failure
        }
    }

    private suspend fun findIndex(): Document? = collection.listSearchIndexes(Document::class.java).name(INDEX_NAME).firstOrNull()

    private fun validateIndex(index: Document) {
        val vector =
            index
                .get("latestDefinition", Document::class.java)
                ?.getList("fields", Document::class.java)
                ?.firstOrNull { it.getString("path") == "vector" && it.getString("type") == "vector" }
        check(
            index.getString("status") != "FAILED" &&
                vector?.getInteger("numDimensions") == dimension && vector.getString("similarity") == "cosine",
        ) {
            "MongoDB index $collectionName/$INDEX_NAME must be a working cosine index with $dimension dimensions"
        }
    }

    override suspend fun finalize() {
        client?.close()
        client = null
    }

    override suspend fun indexDoneCallback() {}

    override suspend fun query(
        query: String,
        topK: Int,
        queryEmbedding: List<Float>?,
    ): List<Map<String, Any>> {
        if (topK <= 0) return emptyList()
        if (collection.find().projection(Document("_id", 1)).firstOrNull() == null) return emptyList()
        val index = checkNotNull(findIndex()) { "Missing MongoDB vector index $collectionName/$INDEX_NAME" }
        validateIndex(index)
        check(index.getBoolean("queryable", false)) { "MongoDB vector index $collectionName/$INDEX_NAME is still building" }
        val vector = checkedVector(queryEmbedding ?: embed(query))
        val search =
            Document("index", INDEX_NAME)
                .append("path", "vector")
                .append("queryVector", vector)
                .append("numCandidates", (topK.toLong() * 20).coerceIn(100, 10_000).toInt())
                .append("limit", topK.coerceAtMost(10_000))
        return collection
            .aggregate<Document>(
                listOf(
                    Document("\$vectorSearch", search),
                    Document("\$addFields", Document("score", Document("\$meta", "vectorSearchScore"))),
                    Document("\$match", Document("score", Document("\$gte", (1 + cosineBetterThanThreshold) / 2))),
                    Document("\$project", Document("vector", 0)),
                ),
            ).toList()
            .map { row ->
                val cosine = 2 * (row["score"] as Number).toDouble() - 1
                row.toStorageMap() + mapOf("score" to cosine, "distance" to cosine)
            }
    }

    override suspend fun upsert(data: Map<String, Map<String, Any>>) {
        val rows =
            data.mapValues { (id, fields) ->
                val content = fields["content"] as? String
                val vector =
                    if (content != null) {
                        embed(content)
                    } else {
                        requireNotNull(fields["vector"] as? List<*>) { "Missing content or vector for '$id'" }
                            .map { (it as Number).toFloat() }
                    }
                fields + ("vector" to checkedVector(vector))
            }
        collection.upsertRows(rows)
    }

    private suspend fun embed(text: String): List<Float> =
        withContext(Dispatchers.IO) {
            embeddingFunc
                .embed(text)
                .content()
                .vector()
                .toList()
        }

    private fun checkedVector(vector: List<Float>): List<Double> {
        require(vector.size == dimension && vector.all { it.isFinite() }) {
            "Expected $dimension finite embedding values for $collectionName"
        }
        return vector.map { it.toDouble() }
    }

    override suspend fun deleteEntity(entityName: String) {
        collection.deleteMany(Filters.eq("entity_name", entityName))
    }

    override suspend fun deleteEntityRelation(entityName: String) {
        collection.deleteMany(Filters.or(Filters.eq("src_id", entityName), Filters.eq("tgt_id", entityName)))
    }

    override suspend fun getById(id: String): Map<String, Any>? = getByIds(listOf(id)).firstOrNull()

    override suspend fun getByIds(ids: List<String>): List<Map<String, Any>> {
        val rows = collection.findIds(ids).associateBy { it.getString("_id") }
        return ids.mapNotNull { rows[it]?.toStorageMap()?.minus("vector") }
    }

    override suspend fun getVectorsByIds(ids: List<String>): Map<String, List<Float>> =
        collection.findIds(ids).associate { row ->
            row.getString("_id") to row.getList("vector", Number::class.java).map { it.toFloat() }
        }

    override suspend fun delete(ids: List<String>) {
        collection.deleteIds(ids)
    }

    override suspend fun drop(): Map<String, String> = collection.clearRows()

    private companion object {
        const val INDEX_NAME = "lightrag_vector"
    }
}
