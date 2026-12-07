package lightrag.operate

import lightrag.core.types.BaseVectorStorage
import lightrag.utils.computeMd5

internal fun entityVectorId(name: String): String = "ent-${computeMd5(name)}"

private fun directedVectorId(
    source: String,
    target: String,
): String = "rel-${computeMd5(source + target)}"

private fun collisionVectorId(
    source: String,
    target: String,
): String = "rel-pair-${computeMd5(relationKey(source, target))}"

private fun Map<String, Any>.matchesRelation(endpoints: List<String>): Boolean =
    listOfNotNull(this["src_id"] as? String, this["tgt_id"] as? String).sorted() == endpoints

internal suspend fun BaseVectorStorage.relationVectorId(
    source: String,
    target: String,
): String {
    val endpoints = listOf(source, target).sorted()
    val canonical = directedVectorId(endpoints[0], endpoints[1])
    val existing = getById(canonical)
    // Concatenation makes (A, BC) and (AB, C) share an ID. Preserve both edges.
    return if (existing == null || existing.matchesRelation(endpoints)) canonical else collisionVectorId(source, target)
}

internal suspend fun BaseVectorStorage.deleteRelationVectors(
    source: String,
    target: String,
    keep: String? = null,
) {
    val endpoints = listOf(source, target).sorted()
    val candidates =
        listOf(
            directedVectorId(source, target),
            directedVectorId(target, source),
            collisionVectorId(source, target),
            computeMd5(relationKey(source, target)),
            computeMd5(endpoints.joinToString("#")),
        )
    val obsolete = candidates.distinct().filter { it != keep && getById(it)?.matchesRelation(endpoints) == true }
    if (obsolete.isNotEmpty()) delete(obsolete)
}
