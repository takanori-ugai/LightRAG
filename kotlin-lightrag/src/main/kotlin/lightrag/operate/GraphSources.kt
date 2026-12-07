package lightrag.operate

import lightrag.core.Constants
import lightrag.core.types.BaseKVStorage

class GraphSourceLimits(
    config: Map<String, Any?> = emptyMap(),
) {
    private val fifo = (config["source_ids_limit_method"] as? String)?.trim()?.equals("FIFO", ignoreCase = true) == true
    private val entities = limit(config, "max_source_ids_per_entity", 200)
    private val relations = limit(config, "max_source_ids_per_relation", 200)
    private val filePaths = limit(config, "max_file_paths", 75)
    private val filePathPlaceholder = config["file_path_more_placeholder"] as? String ?: "truncated"

    internal fun visible(
        ids: List<String>,
        relation: Boolean,
    ): List<String> = capped(ids, if (relation) relations else entities)

    internal fun truncation(
        full: List<String>,
        visible: List<String>,
    ): String =
        when {
            full.size == visible.size -> ""
            fifo -> "FIFO ${visible.size}/${full.size}"
            else -> "KEEP Old"
        }

    internal fun accepts(
        id: String,
        visible: List<String>,
    ): Boolean = fifo || id.isBlank() || id in visible

    internal fun paths(paths: List<String>): String {
        val prefix = "...$filePathPlaceholder..."
        val unique = paths.filterNot { it.startsWith("...$filePathPlaceholder") }.distinct()
        val visible = capped(unique, filePaths)
        val result = if (unique.size > visible.size) visible + (prefix + if (fifo) "(FIFO)" else "(KEEP Old)") else visible
        return result.joinToString(Constants.GRAPH_FIELD_SEP)
    }

    private fun capped(
        ids: List<String>,
        limit: Int,
    ): List<String> = if (fifo) ids.takeLast(limit) else ids.take(limit)

    private fun limit(
        config: Map<String, Any?>,
        key: String,
        default: Int,
    ): Int = ((config[key] as? Number)?.toInt() ?: default).coerceAtLeast(0)
}

internal fun String?.graphSources(): List<String> = orEmpty().split(Constants.GRAPH_FIELD_SEP).filter(String::isNotBlank).distinct()

internal fun isEvidence(source: String): Boolean = source.isNotBlank() && source != "manual_creation" && source != "UNKNOWN"

internal suspend fun BaseKVStorage?.trackedSources(
    key: String,
    fallback: String?,
): List<String> {
    val row = this?.getById(key) ?: return fallback.graphSources().filter(::isEvidence)
    val ids = row["chunk_ids"] as? List<*> ?: error("Invalid chunk tracking row for $key")
    return ids.map { checkNotNull(it as? String) { "Invalid chunk ID for $key" } }.filter(::isEvidence).distinct()
}

internal suspend fun BaseKVStorage?.writeSources(
    key: String,
    ids: List<String>,
) {
    writeSources(mapOf(key to ids))
}

internal suspend fun BaseKVStorage?.writeSources(rows: Map<String, List<String>>) {
    if (this == null || rows.isEmpty()) return
    upsert(rows.mapValues { (_, ids) -> mapOf("chunk_ids" to ids, "count" to ids.size) })
    // A failed graph write may leave extra attribution. Retry reuses the
    // document's extraction and reconciles it without dropping existing evidence.
    indexDoneCallback()
}

internal fun Map<String, String>?.hasManualContribution(): Boolean =
    this?.get("manual_contribution") == "true" || "manual_creation" in this?.get("source_id").graphSources()

internal fun String?.realGraphSources(): List<String> = graphSources().filter(::isEvidence)

internal suspend fun BaseKVStorage.updateSources(
    key: String,
    old: String?,
    updated: String?,
    journal: BaseKVStorage,
    checkpoint: String,
    writeGraph: suspend () -> Unit,
) {
    val previous = trackedSources(key, old)
    val oldIds = old.realGraphSources().toSet()
    val newIds = updated.realGraphSources().toSet()
    val pending = (journal.getById(checkpoint)?.get("retiring_chunk_ids") as? List<*>)?.filterIsInstance<String>().orEmpty()
    val retired = (pending + (oldIds - newIds)).toSet() - newIds
    val enlarged = (previous + newIds).distinct()
    if (retired.isNotEmpty() || pending.isNotEmpty()) {
        // The graph projection cannot recover a retirement after the graph commits.
        journal.upsert(mapOf(checkpoint to mapOf("retiring_chunk_ids" to retired.toList())))
        journal.indexDoneCallback()
    }
    if (enlarged != previous || retired.isNotEmpty() || newIds.isNotEmpty()) writeSources(key, enlarged)
    writeGraph()
    if (retired.isNotEmpty() || pending.isNotEmpty()) {
        writeSources(key, enlarged.filterNot { it in retired })
        journal.delete(listOf(checkpoint))
        journal.indexDoneCallback()
    }
}
