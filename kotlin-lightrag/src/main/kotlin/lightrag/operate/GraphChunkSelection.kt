package lightrag.operate

import dev.langchain4j.data.embedding.Embedding
import dev.langchain4j.store.embedding.CosineSimilarity
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import lightrag.core.Constants
import lightrag.core.types.BaseVectorStorage
import kotlin.math.round

private val logger = KotlinLogging.logger {}

internal fun graphChunkGroups(
    records: List<Map<String, Any>>,
    excluded: Set<String>,
): List<List<String>> {
    val counts = mutableMapOf<String, Int>()
    val groups =
        records.mapNotNull { record ->
            val firstOccurrences =
                (record["source_id"] as? String)
                    .orEmpty()
                    .split(Constants.GRAPH_FIELD_SEP)
                    .map(String::trim)
                    .filter { it.isNotEmpty() && it != "UNKNOWN" && it != "manual_creation" && it !in excluded }
                    .filter { id ->
                        val count = (counts[id] ?: 0) + 1
                        counts[id] = count
                        count == 1
                    }
            firstOccurrences.takeIf { it.isNotEmpty() }
        }
    return groups.map { ids -> ids.sortedByDescending { counts.getValue(it) } }
}

internal fun selectByWeight(
    groups: List<List<String>>,
    limit: Int,
): List<String> {
    if (groups.isEmpty() || limit <= 0) return emptyList()
    if (groups.size == 1) return groups.single().take(limit)
    val selected = mutableListOf<String>()
    val unused = mutableListOf<String>()
    var remaining = 0
    groups.forEachIndexed { index, ids ->
        val quota = round(limit - index.toDouble() / (groups.size - 1) * (limit - 1)).toInt()
        selected.addAll(ids.take(quota))
        unused.addAll(ids.drop(quota))
        remaining += (quota - ids.size).coerceAtLeast(0)
    }
    return selected + unused.take(remaining)
}

internal suspend fun selectBySimilarity(
    groups: List<List<String>>,
    limit: Int,
    vectors: BaseVectorStorage,
    queryEmbedding: () -> Embedding,
): List<String> {
    val ids = groups.flatten()
    if (ids.isEmpty() || limit <= 0) return emptyList()
    return try {
        val stored = vectors.getVectorsByIds(ids).filterValues { it.isNotEmpty() }
        if (!stored.keys.containsAll(ids)) {
            logger.warn { "Missing stored vectors for graph chunk candidates; using weighted selection" }
            return emptyList()
        }
        val query = queryEmbedding()
        val quota = (limit.toLong() * groups.size / 2).coerceIn(1, ids.size.toLong()).toInt()
        ids
            .mapNotNull { id ->
                val vector = stored.getValue(id)
                if (vector.size != query.dimension() || vector.isEmpty()) return@mapNotNull null
                val score = CosineSimilarity.between(query, Embedding.from(vector.toFloatArray()))
                if (score.isFinite()) id to score else null
            }.sortedByDescending { it.second }
            .take(quota)
            .map { it.first }
    } catch (e: CancellationException) {
        throw e
    } catch (e: Exception) {
        logger.warn { "Could not rank graph chunks by vector similarity (${e.javaClass.simpleName}); using weighted selection" }
        emptyList()
    }
}
