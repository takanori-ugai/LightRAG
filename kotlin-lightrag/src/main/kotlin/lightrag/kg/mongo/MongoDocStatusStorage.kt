package lightrag.kg.mongo

import com.mongodb.client.model.Aggregates
import com.mongodb.client.model.Filters
import com.mongodb.client.model.Indexes
import com.mongodb.client.model.Sorts
import dev.langchain4j.model.embedding.EmbeddingModel
import kotlinx.coroutines.flow.firstOrNull
import kotlinx.coroutines.flow.toList
import lightrag.core.types.DocProcessingStatus
import lightrag.core.types.DocStatus
import lightrag.core.types.DocStatusStorage
import org.bson.Document
import org.bson.conversions.Bson

class MongoDocStatusStorage(
    namespace: String,
    workspace: String,
    globalConfig: Map<String, Any?>,
    embeddingFunc: EmbeddingModel,
) : MongoKVStorage(namespace, workspace, globalConfig, embeddingFunc, family = "status"),
    DocStatusStorage {
    override suspend fun initializeIndexes() {
        collection.createIndex(Indexes.ascending("status"))
        collection.createIndex(Indexes.ascending("track_id"))
        collection.createIndex(Indexes.ascending("file_path"))
    }

    override suspend fun upsert(data: Map<String, Map<String, Any>>) {
        collection.upsertRows(
            data,
            mapOf(
                "status" to DocStatus.PENDING.value,
                "content_summary" to "",
                "content_length" to 0,
                "file_path" to "",
                "created_at" to "",
                "updated_at" to "",
            ),
        )
    }

    override suspend fun getStatusCounts(): Map<String, Int> =
        collection
            .aggregate<Document>(
                listOf(
                    Aggregates.group(
                        "\$status",
                        com.mongodb.client.model.Accumulators
                            .sum("count", 1),
                    ),
                ),
            ).toList()
            .associate { it.getString("_id") to (it["count"] as Number).toInt() }

    override suspend fun getAllStatusCounts(): Map<String, Int> = getStatusCounts()

    override suspend fun getDocsByStatus(status: DocStatus): Map<String, DocProcessingStatus> =
        findStatuses(Filters.eq("status", status.value))

    override suspend fun getDocsByTrackId(trackId: String): Map<String, DocProcessingStatus> = findStatuses(Filters.eq("track_id", trackId))

    override suspend fun getDocByFilePath(filePath: String): Map<String, Any>? =
        collection.find(Filters.eq("file_path", filePath)).firstOrNull()?.toStorageMap()

    override suspend fun getDocsPaginated(
        statusFilter: DocStatus?,
        page: Int,
        pageSize: Int,
        sortField: String,
        sortDirection: String,
    ): Pair<List<Pair<String, DocProcessingStatus>>, Int> {
        require(page >= 1 && pageSize > 0)
        val filter = statusFilter?.let { Filters.eq("status", it.value) } ?: Document()
        val field =
            when (sortField) {
                "created_at", "updated_at", "file_path" -> sortField
                else -> "_id"
            }
        val fields = if (field == "_id") listOf(field) else listOf(field, "_id")
        val sort = if (sortDirection == "desc") Sorts.descending(fields) else Sorts.ascending(fields)
        val total = collection.countDocuments(filter)
        val offset = (page - 1L) * pageSize
        if (offset >= total) return emptyList<Pair<String, DocProcessingStatus>>() to total.toInt()
        val rows =
            collection
                .find(filter)
                .sort(sort)
                .skip(Math.toIntExact(offset))
                .limit(pageSize)
                .toList()
        return rows.map { it.getString("_id") to it.toStatus() } to total.toInt()
    }

    private suspend fun findStatuses(filter: Bson): Map<String, DocProcessingStatus> =
        collection.find(filter).toList().associate { it.getString("_id") to it.toStatus() }
}

private fun Document.toStatus() =
    DocProcessingStatus(
        contentSummary = getString("content_summary") ?: "",
        contentLength = this["content_length"]?.toString()?.toIntOrNull() ?: 0,
        filePath = getString("file_path") ?: "",
        status = DocStatus.entries.first { it.value == getString("status") },
        createdAt = getString("created_at") ?: "",
        updatedAt = getString("updated_at") ?: "",
        trackId = getString("track_id"),
        chunksCount = this["chunks_count"]?.toString()?.toIntOrNull(),
        chunksList = getList("chunks_list", String::class.java),
        errorMsg = getString("error_msg"),
        metadata = (this["metadata"] as? Document)?.mapValues { it.value.toString() }.orEmpty(),
        multimodalProcessed = getBoolean("multimodal_processed"),
    )
