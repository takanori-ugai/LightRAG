package lightrag.api.routers

import io.github.oshai.kotlinlogging.KotlinLogging
import io.ktor.http.HttpStatusCode
import io.ktor.server.application.Application
import io.ktor.server.application.ApplicationCall
import io.ktor.server.application.call
import io.ktor.server.request.receive
import io.ktor.server.response.respond
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.route
import io.ktor.server.routing.routing
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import lightrag.core.Constants
import lightrag.core.LightRAG
import lightrag.operate.deleteRelationVectors
import lightrag.operate.entityVectorId
import lightrag.operate.hasManualContribution
import lightrag.operate.realGraphSources
import lightrag.operate.relationKey
import lightrag.operate.relationVectorId
import lightrag.operate.trackedSources
import lightrag.operate.updateSources
import lightrag.operate.writeSources
import lightrag.services.StorageManager
import lightrag.utils.AnyValueSerializer
import lightrag.utils.computeMd5

private val logger = KotlinLogging.logger {}

/**
 * Represents the request body for updating an entity.
 * @property entityName The name of the entity to update.
 * @property updatedData A map of the data to update.
 * @property allowRename Whether to allow renaming the entity.
 * @property allowMerge Whether to allow merging the entity.
 */
@Serializable
data class EntityUpdateRequest(
    @SerialName("entity_name")
    val entityName: String,
    // Simplified to String map
    @SerialName("updated_data")
    val updatedData: Map<String, String>,
    @SerialName("allow_rename")
    val allowRename: Boolean = false,
    @SerialName("allow_merge")
    val allowMerge: Boolean = false,
)

/**
 * Represents the request body for updating a relation.
 * @property sourceId The source entity ID.
 * @property targetId The target entity ID.
 * @property updatedData The updated relation data.
 */
@Serializable
data class RelationUpdateRequest(
    @SerialName("source_id")
    val sourceId: String,
    @SerialName("target_id")
    val targetId: String,
    @SerialName("updated_data")
    val updatedData: Map<String, String>,
)

/**
 * Represents the request body for creating an entity.
 * @property entityName The name of the entity to create.
 * @property entityData A map of the entity's data.
 */
@Serializable
data class EntityCreateRequest(
    @SerialName("entity_name")
    val entityName: String,
    // Simplified
    @SerialName("entity_data")
    val entityData: Map<String, String>,
)

/**
 * Represents the request body for creating a relation.
 * @property sourceEntity The source entity of the relation.
 * @property targetEntity The target entity of the relation.
 * @property relationData A map of the relation's data.
 */
@Serializable
data class RelationCreateRequest(
    @SerialName("source_entity")
    val sourceEntity: String,
    @SerialName("target_entity")
    val targetEntity: String,
    // Simplified
    @SerialName("relation_data")
    val relationData: Map<String, String>,
)

/**
 * Represents the request body for merging entities.
 * @property entitiesToChange The list of entities to merge.
 * @property entityToChangeInto The entity to merge into.
 */
@Serializable
data class EntityMergeRequest(
    @SerialName("entities_to_change")
    val entitiesToChange: List<String>,
    @SerialName("entity_to_change_into")
    val entityToChangeInto: String,
)

/**
 * Configures the graph-related routes for the Ktor application.
 *
 * This function sets up endpoints for interacting with the knowledge graph,
 * including listing labels, retrieving graphs, and creating/editing entities and relations.
 *
 * @param rag The LightRAG instance to be used for graph operations.
 */
fun Application.configureGraphRoutes(rag: LightRAG) {
    logger.info { "Configuring graph routes for LightRAG storage manager ${rag.storageManager}" }
    routing {
        get("/graph/label/list") {
            runCatching { rag.storageManager.chunkEntityRelationGraph.getAllLabels() }
                .onSuccess { call.respond(it) }
                .onFailure {
                    logger.error(it) { "Error getting graph labels" }
                    call.respond(
                        HttpStatusCode.InternalServerError,
                        mapOf("status" to "error", "message" to "Error getting graph labels: ${it.message}"),
                    )
                }
        }

        get("/graph/label/popular") {
            val limit =
                call.request.queryParameters["limit"]
                    ?.toIntOrNull()
                    ?.coerceIn(1, 1000)
                    ?: 300
            runCatching { rag.storageManager.chunkEntityRelationGraph.getPopularLabels(limit) }
                .onSuccess { call.respond(it) }
                .onFailure {
                    logger.error(it) { "Error getting popular labels" }
                    call.respond(
                        HttpStatusCode.InternalServerError,
                        mapOf("status" to "error", "message" to "Error getting popular labels: ${it.message}"),
                    )
                }
        }

        get("/graph/label/search") {
            val query = call.request.queryParameters["q"]
            if (query.isNullOrBlank()) {
                call.respond(HttpStatusCode.BadRequest, mapOf("status" to "error", "message" to "Missing q parameter"))
                return@get
            }
            val limit =
                call.request.queryParameters["limit"]
                    ?.toIntOrNull()
                    ?.coerceIn(1, 100)
                    ?: 50
            runCatching { rag.storageManager.chunkEntityRelationGraph.searchLabels(query, limit) }
                .onSuccess { call.respond(it) }
                .onFailure {
                    logger.error(it) { "Error searching labels for query '$query'" }
                    call.respond(
                        HttpStatusCode.InternalServerError,
                        mapOf("status" to "error", "message" to "Error searching labels: ${it.message}"),
                    )
                }
        }

        get("/graph/entity/exists") {
            val name = call.request.queryParameters["name"]
            if (name.isNullOrBlank()) {
                call.respond(HttpStatusCode.BadRequest, mapOf("status" to "error", "message" to "Missing name parameter"))
                return@get
            }
            runCatching { rag.storageManager.chunkEntityRelationGraph.hasNode(name) }
                .onSuccess { call.respond(mapOf("exists" to it)) }
                .onFailure {
                    logger.error(it) { "Error checking entity existence for $name" }
                    call.respond(
                        HttpStatusCode.InternalServerError,
                        mapOf("status" to "error", "message" to "Error checking entity existence: ${it.message}"),
                    )
                }
        }

        route("/graph") {
            post("/entity/edit") {
                val request = call.receive<EntityUpdateRequest>()
                val graph = rag.storageManager.chunkEntityRelationGraph
                val entitiesVdb = rag.storageManager.entitiesVdb
                val relationshipsVdb = rag.storageManager.relationshipsVdb

                val desiredName = request.updatedData["entity_name"] ?: request.entityName
                val renaming = desiredName != request.entityName

                if (renaming && !request.allowRename) {
                    call.respond(
                        HttpStatusCode.BadRequest,
                        mapOf("status" to "error", "message" to "Renaming not allowed; set allow_rename=true"),
                    )
                    return@post
                }

                runCatching {
                    rag.storageManager.documentWriteLock.withLock {
                        val manager = rag.storageManager
                        val renameKey =
                            computeMd5(
                                Json.encodeToString(
                                    listOf(
                                        "rename",
                                        request.entityName,
                                        desiredName,
                                        request.allowMerge.toString(),
                                        graphRecordDigest(request.updatedData),
                                    ),
                                ),
                            )
                        val renamePending = renaming && manager.graphMutations.getById(renameKey) != null
                        val existing =
                            graph.getNode(request.entityName)
                                ?: if (renamePending) graph.getNode(desiredName) else null
                        if (existing == null) {
                            call.respond(
                                HttpStatusCode.NotFound,
                                mapOf("status" to "error", "message" to "Entity '${request.entityName}' not found"),
                            )
                            return@post
                        }

                        val targetExists = renaming && graph.hasNode(desiredName)
                        if (targetExists && !request.allowMerge && !renamePending) {
                            call.respond(
                                HttpStatusCode.BadRequest,
                                mapOf(
                                    "status" to "error",
                                    "message" to "Target entity '$desiredName' already exists; set allow_merge=true to merge",
                                ),
                            )
                            return@post
                        }

                        val operationSummary =
                            mutableMapOf<String, Any?>(
                                "merged" to (targetExists && request.allowMerge),
                                "merge_status" to if (targetExists && request.allowMerge) "success" else "not_attempted",
                                "merge_error" to null,
                                "operation_status" to "success",
                                "target_entity" to if (renaming) desiredName else null,
                                "final_entity" to desiredName,
                                "renamed" to renaming,
                            )

                        val baseNode =
                            if (targetExists) {
                                val merged = graph.getNode(desiredName)?.toMutableMap() ?: mutableMapOf()
                                existing.forEach { (k, v) -> merged.putIfAbsent(k, v) }
                                merged
                            } else {
                                existing.toMutableMap()
                            }
                        baseNode.putAll(request.updatedData)
                        baseNode["entity_id"] = desiredName
                        baseNode["manual_contribution"] =
                            (
                                existing.hasManualContribution() ||
                                    listOf("description", "entity_type").any { key ->
                                        key in request.updatedData && request.updatedData[key] != existing[key]
                                    }
                            ).toString()

                        if (renaming) {
                            manager.redirectEntity(request.entityName, desiredName, baseNode, renameKey, request.updatedData["source_id"])
                            manager.graphMutations.delete(listOf(renameKey))
                            manager.graphMutations.indexDoneCallback()
                        } else {
                            manager.entityChunks.updateSources(
                                desiredName,
                                existing["source_id"],
                                baseNode["source_id"],
                                manager.graphMutations,
                                computeMd5(Json.encodeToString(listOf("edit-entity", desiredName))),
                            ) {
                                graph.upsertNode(desiredName, baseNode)
                                graph.indexDoneCallback()
                            }
                        }

                        if (!renaming) manager.indexRedirectTarget(desiredName, baseNode)

                        mapOf(
                            "status" to "success",
                            "message" to "Entity updated successfully",
                            "data" to baseNode,
                            "operation_summary" to operationSummary,
                        )
                    }
                }.onSuccess { response ->
                    call.respondGraphMutation(response)
                }.onFailure {
                    logger.error(it) { "Error updating entity '${request.entityName}'" }
                    call.respond(
                        HttpStatusCode.InternalServerError,
                        mapOf("status" to "error", "message" to "Error updating entity: ${it.message}"),
                    )
                }
            }

            post("/relation/edit") {
                val request = call.receive<RelationUpdateRequest>()
                val graph = rag.storageManager.chunkEntityRelationGraph
                runCatching {
                    rag.storageManager.documentWriteLock.withLock {
                        val existing = graph.getEdge(request.sourceId, request.targetId)
                        if (existing == null) {
                            call.respond(
                                HttpStatusCode.NotFound,
                                mapOf(
                                    "status" to "error",
                                    "message" to "Relation between '${request.sourceId}' and '${request.targetId}' not found",
                                ),
                            )
                            return@post
                        }

                        val updated = existing.toMutableMap()
                        updated.putAll(request.updatedData)
                        updated["manual_contribution"] =
                            (
                                existing.hasManualContribution() ||
                                    listOf("description", "keywords").any { key ->
                                        key in request.updatedData && request.updatedData[key] != existing[key]
                                    }
                            ).toString()
                        updated["src_id"] = request.sourceId
                        updated["tgt_id"] = request.targetId
                        val retainedApplied =
                            (existing["applied_source_ids"] ?: existing["source_id"]).realGraphSources() -
                                (existing["source_id"].realGraphSources().toSet() - updated["source_id"].realGraphSources().toSet())
                        updated["applied_source_ids"] =
                            (retainedApplied + updated["source_id"].realGraphSources())
                                .distinct()
                                .joinToString(Constants.GRAPH_FIELD_SEP)
                        updated.setRelationWeight(strict = "weight" in request.updatedData || "source_id" in request.updatedData)

                        val vectorId = rag.storageManager.relationshipsVdb.relationVectorId(request.sourceId, request.targetId)

                        val description = updated["description"] ?: ""
                        val keywords = updated["keywords"] ?: ""
                        val relContent = "$keywords\t${request.sourceId}\n${request.targetId}\n$description"
                        val vdbData =
                            mapOf(
                                vectorId to
                                    mapOf(
                                        "content" to relContent,
                                        "src_id" to request.sourceId,
                                        "tgt_id" to request.targetId,
                                    ),
                            )
                        val key = relationKey(request.sourceId, request.targetId)
                        rag.storageManager.relationChunks.updateSources(
                            key,
                            existing["source_id"],
                            updated["source_id"],
                            rag.storageManager.graphMutations,
                            computeMd5(Json.encodeToString(listOf("edit-relation", key))),
                        ) {
                            graph.upsertEdge(request.sourceId, request.targetId, updated)
                            graph.indexDoneCallback()
                        }
                        rag.storageManager.relationshipsVdb.upsert(vdbData)
                        rag.storageManager.relationshipsVdb.deleteRelationVectors(
                            request.sourceId,
                            request.targetId,
                            keep = vectorId,
                        )

                        updated
                    }
                }.onSuccess {
                    call.respondGraphMutation(
                        mapOf(
                            "status" to "success",
                            "message" to "Relation updated successfully",
                            "data" to it,
                        ),
                    )
                }.onFailure {
                    logger.error(it) {
                        "Error updating relation between '${request.sourceId}' and '${request.targetId}'"
                    }
                    call.respond(
                        if (it is IllegalArgumentException) HttpStatusCode.BadRequest else HttpStatusCode.InternalServerError,
                        mapOf("status" to "error", "message" to "Error updating relation: ${it.message}"),
                    )
                }
            }

            post("/entity/create") {
                val request = call.receive<EntityCreateRequest>()
                val graph = rag.storageManager.chunkEntityRelationGraph
                if (request.entityName.isBlank()) {
                    call.respond(
                        HttpStatusCode.BadRequest,
                        mapOf("status" to "error", "message" to "entity_name cannot be blank"),
                    )
                    return@post
                }

                runCatching {
                    rag.storageManager.documentWriteLock.withLock {
                        require(!graph.hasNode(request.entityName)) { "Entity '${request.entityName}' already exists" }
                        val data = request.entityData.toMutableMap()
                        data.putIfAbsent("entity_id", request.entityName)
                        data["manual_contribution"] = "true"
                        val tracking = rag.storageManager.entityChunks
                        val priorTracking = tracking.getById(request.entityName)

                        val description = data["description"] ?: ""
                        val vdbData =
                            mapOf(
                                entityVectorId(request.entityName) to
                                    mapOf(
                                        "content" to "${request.entityName}\n$description",
                                        "entity_name" to request.entityName,
                                    ),
                            )
                        try {
                            tracking.writeSources(request.entityName, data["source_id"].realGraphSources())
                            rag.storageManager.entitiesVdb.upsert(vdbData)
                            graph.upsertNode(request.entityName, data)
                        } catch (failure: Exception) {
                            kotlinx.coroutines.withContext(kotlinx.coroutines.NonCancellable) {
                                // Keep derived rows if the graph commit is ambiguous. A retry can rewrite them.
                                val absent = runCatching { !graph.hasNode(request.entityName) }
                                absent.exceptionOrNull()?.takeIf { it !== failure }?.let(failure::addSuppressed)
                                if (absent.getOrNull() == true) {
                                    runCatching {
                                        if (priorTracking == null) {
                                            tracking.delete(listOf(request.entityName))
                                        } else {
                                            tracking.upsert(mapOf(request.entityName to priorTracking))
                                        }
                                        tracking.indexDoneCallback()
                                    }.exceptionOrNull()?.takeIf { it !== failure }?.let(failure::addSuppressed)
                                    runCatching { rag.storageManager.entitiesVdb.delete(vdbData.keys.toList()) }
                                        .exceptionOrNull()
                                        ?.takeIf { it !== failure }
                                        ?.let(failure::addSuppressed)
                                }
                            }
                            throw failure
                        }

                        data
                    }
                }.onSuccess {
                    call.respondGraphMutation(
                        mapOf(
                            "status" to "success",
                            "message" to "Entity '${request.entityName}' created successfully",
                            "data" to it,
                        ),
                    )
                }.onFailure {
                    logger.error(it) { "Error creating entity '${request.entityName}'" }
                    val status =
                        if (it is IllegalArgumentException) {
                            HttpStatusCode.BadRequest
                        } else {
                            HttpStatusCode.InternalServerError
                        }
                    call.respond(
                        status,
                        mapOf("status" to "error", "message" to "Error creating entity: ${it.message}"),
                    )
                }
            }

            post("/relation/create") {
                val request = call.receive<RelationCreateRequest>()
                val graph = rag.storageManager.chunkEntityRelationGraph
                runCatching {
                    rag.storageManager.documentWriteLock.withLock {
                        require(graph.hasNode(request.sourceEntity) && graph.hasNode(request.targetEntity)) {
                            "Both source and target entities must exist"
                        }
                        require(request.sourceEntity != request.targetEntity) { "A relation requires two distinct entities" }
                        require(graph.getEdge(request.sourceEntity, request.targetEntity) == null) { "Relation already exists" }
                        val data = request.relationData.toMutableMap()
                        data["src_id"] = request.sourceEntity
                        data["tgt_id"] = request.targetEntity
                        data.putIfAbsent("source_id", "")
                        data.putIfAbsent("file_path", "manual_creation")
                        data["manual_contribution"] = "true"
                        data["applied_source_ids"] = data["source_id"].realGraphSources().joinToString(Constants.GRAPH_FIELD_SEP)
                        data.setRelationWeight(strict = true)

                        val vectorId = rag.storageManager.relationshipsVdb.relationVectorId(request.sourceEntity, request.targetEntity)

                        val description = data["description"] ?: ""
                        val keywords = data["keywords"] ?: ""
                        val relContent = "$keywords\t${request.sourceEntity}\n${request.targetEntity}\n$description"
                        val vdbData =
                            mapOf(
                                vectorId to
                                    mapOf(
                                        "content" to relContent,
                                        "src_id" to request.sourceEntity,
                                        "tgt_id" to request.targetEntity,
                                    ),
                            )
                        val key = relationKey(request.sourceEntity, request.targetEntity)
                        rag.storageManager.relationshipsVdb.upsert(vdbData)
                        rag.storageManager.relationshipsVdb.deleteRelationVectors(
                            request.sourceEntity,
                            request.targetEntity,
                            keep = vectorId,
                        )
                        rag.storageManager.relationshipsVdb.indexDoneCallback()
                        // A failed graph publication can leave an indexed candidate. A create retry rewrites it.
                        rag.storageManager.relationChunks.writeSources(key, data["source_id"].realGraphSources())
                        graph.upsertEdge(request.sourceEntity, request.targetEntity, data)
                        graph.indexDoneCallback()

                        data
                    }
                }.onSuccess {
                    call.respondGraphMutation(
                        mapOf(
                            "status" to "success",
                            "message" to "Relation created successfully between '${request.sourceEntity}' and '${request.targetEntity}'",
                            "data" to it,
                        ),
                    )
                }.onFailure {
                    logger.error(it) {
                        "Error creating relation between '${request.sourceEntity}' and '${request.targetEntity}'"
                    }
                    call.respond(
                        if (it is IllegalArgumentException) HttpStatusCode.BadRequest else HttpStatusCode.InternalServerError,
                        mapOf("status" to "error", "message" to "Error creating relation: ${it.message}"),
                    )
                }
            }

            post("/entities/merge") {
                val request = call.receive<EntityMergeRequest>()
                val graph = rag.storageManager.chunkEntityRelationGraph

                if (request.entitiesToChange.isEmpty()) {
                    call.respond(
                        HttpStatusCode.BadRequest,
                        mapOf("status" to "error", "message" to "entities_to_change cannot be empty"),
                    )
                    return@post
                }

                runCatching {
                    rag.storageManager.documentWriteLock.withLock {
                        require(graph.hasNode(request.entityToChangeInto)) {
                            "Target entity '${request.entityToChangeInto}' does not exist"
                        }

                        val manager = rag.storageManager
                        val sources = request.entitiesToChange.distinct()
                        val destination = request.entityToChangeInto
                        require(destination !in sources) { "The target cannot be a source entity" }
                        val operation = computeMd5(Json.encodeToString(listOf("merge", destination) + sources))
                        if (manager.graphMutations.getById(operation) == null) {
                            sources.forEach { source ->
                                require(graph.hasNode(source)) { "Source entity '$source' does not exist" }
                            }
                            manager.graphMutations.upsert(mapOf(operation to mapOf("validated" to true)))
                        }
                        manager.graphMutations.indexDoneCallback()
                        val checkpoints =
                            sources.mapIndexed { index, source ->
                                val key = "$operation-$index"
                                val target = checkNotNull(graph.getNode(destination)).toMutableMap()
                                manager.redirectEntity(source, destination, target, key)
                                key
                            }
                        manager.graphMutations.delete(checkpoints + operation)
                        manager.graphMutations.indexDoneCallback()

                        mapOf(
                            "merged_entity" to request.entityToChangeInto,
                            "deleted_entities" to request.entitiesToChange,
                        )
                    }
                }.onSuccess {
                    call.respondGraphMutation(
                        mapOf(
                            "status" to "success",
                            "message" to
                                "Successfully merged ${request.entitiesToChange.size} entities into '${request.entityToChangeInto}'",
                            "data" to it,
                        ),
                    )
                }.onFailure {
                    logger.error(it) {
                        "Error merging entities ${request.entitiesToChange} into '${request.entityToChangeInto}'"
                    }
                    val status =
                        if (it is IllegalArgumentException) {
                            HttpStatusCode.BadRequest
                        } else {
                            HttpStatusCode.InternalServerError
                        }
                    call.respond(
                        status,
                        mapOf("status" to "error", "message" to "Error merging entities: ${it.message}"),
                    )
                }
            }
        }

        get("/graph/graphs") {
            val label = call.request.queryParameters["label"]
            if (label.isNullOrBlank()) {
                call.respond(HttpStatusCode.BadRequest, mapOf("status" to "error", "message" to "Missing label parameter"))
                return@get
            }
            val maxDepth = call.request.queryParameters["max_depth"]?.toIntOrNull() ?: 3
            val maxNodes = call.request.queryParameters["max_nodes"]?.toIntOrNull() ?: 1000

            runCatching {
                rag.storageManager.chunkEntityRelationGraph.getKnowledgeGraph(
                    nodeLabel = label,
                    maxDepth = maxDepth,
                    maxNodes = maxNodes,
                )
            }.onSuccess { graph ->
                call.respond(graph)
            }.onFailure {
                logger.error(it) { "Error getting knowledge graph for label '$label'" }
                call.respond(
                    HttpStatusCode.InternalServerError,
                    mapOf("status" to "error", "message" to "Error getting knowledge graph: ${it.message}"),
                )
            }
        }
    }
}

private fun MutableMap<String, String>.setRelationWeight(strict: Boolean) {
    val input = this["weight"]
    val weight = if (input == null) 1.0 else requireNotNull(input.toDoubleOrNull()) { "Relation weight must be numeric" }
    require(weight.isFinite() && weight >= 0) { "Relation weight must be finite and non-negative" }
    val evidenceCount = this["source_id"].realGraphSources().size
    require(
        !strict || weight >= evidenceCount,
    ) { "Relation weight cannot be less than its distinct-source evidence count ($evidenceCount)" }
    this["weight"] = maxOf(weight, evidenceCount.toDouble()).toString()
}

private suspend fun StorageManager.indexRedirectTarget(
    target: String,
    data: Map<String, String>,
) {
    entitiesVdb.upsert(
        mapOf(
            entityVectorId(target) to
                mapOf(
                    "content" to "$target\n${data["description"].orEmpty()}",
                    "entity_name" to target,
                ),
        ),
    )
    entitiesVdb.delete(listOf(computeMd5(target)))
    entitiesVdb.indexDoneCallback()
}

private suspend fun StorageManager.redirectEntity(
    source: String,
    target: String,
    data: MutableMap<String, String>,
    checkpoint: String,
    explicitSourceId: String? = null,
) {
    val graph = chunkEntityRelationGraph
    val journal = graphMutations.getById(checkpoint)
    val retired = journal?.get("retired") as? List<*>
    if (retired != null) {
        // The destination and its vectors were committed before the retirement checkpoint.
        graphMutations.indexDoneCallback()
        val current = graph.getNode(source)
        require(current == null || graphRecordDigest(current) == journal["source_digest"]) {
            "Source entity '$source' changed while the graph redirect was pending"
        }
        graph.deleteNode(source)
        graph.indexDoneCallback()
        entityChunks.delete(listOf(source))
        relationChunks.delete(retired.map { checkNotNull(it as? String) })
        entityChunks.indexDoneCallback()
        relationChunks.indexDoneCallback()
        graph.getNode(target)?.let(data::putAll)
        return
    }
    val original = checkNotNull(graph.getNode(source))
    val destination = graph.getNode(target)
    val targetExisted = journal?.get("target_existed") as? Boolean ?: (destination != null)
    if (journal == null) {
        graphMutations.upsert(mapOf(checkpoint to mapOf("target_existed" to targetExisted)))
    }
    graphMutations.indexDoneCallback()
    val oldIds = entityChunks.trackedSources(source, original["source_id"])
    val targetIds = if (targetExisted) entityChunks.trackedSources(target, destination?.get("source_id")) else emptyList()
    val explicit = explicitSourceId.realGraphSources()
    val visibleOriginal = original["source_id"].realGraphSources().toSet()
    val retained = if (!targetExisted && explicitSourceId != null) oldIds - (visibleOriginal - explicit.toSet()) else oldIds
    val combined = (targetIds + retained + (explicit - visibleOriginal)).distinct()
    entityChunks.writeSources(target, combined)
    data["manual_contribution"] =
        (data.hasManualContribution() || original.hasManualContribution() || destination.hasManualContribution()).toString()
    data["source_id"] = sourceLimits.visible(combined, relation = false).joinToString(Constants.GRAPH_FIELD_SEP)
    graph.upsertNode(target, data)

    val retiring = mutableListOf<String>()
    for ((src, tgt) in graph.getNodeEdges(source).orEmpty()) {
        val other = if (src == source) tgt else src
        val edge = graph.getEdge(src, tgt).orEmpty()
        val previousKey = relationKey(src, tgt)
        retiring.add(previousKey)
        if (other == target) continue

        val redirectedKey = relationKey(target, other)
        val existing = graph.getEdge(target, other).orEmpty()
        val sources =
            (
                relationChunks.trackedSources(redirectedKey, existing["source_id"]) +
                    relationChunks.trackedSources(previousKey, edge["source_id"])
            ).distinct()
        relationChunks.writeSources(redirectedKey, sources)
        val ids = sourceLimits.visible(sources, relation = true)
        val weight = maxOf(edge["weight"]?.toDoubleOrNull() ?: 1.0, existing["weight"]?.toDoubleOrNull() ?: 0.0, sources.size.toDouble())
        val redirected = (
            existing + edge +
                mapOf(
                    "src_id" to target,
                    "tgt_id" to other,
                    "source_id" to ids.joinToString(Constants.GRAPH_FIELD_SEP),
                    "weight" to weight.toString(),
                    "applied_source_ids" to
                        (
                            (existing["applied_source_ids"] ?: existing["source_id"]).realGraphSources() +
                                (edge["applied_source_ids"] ?: edge["source_id"]).realGraphSources()
                        ).distinct().joinToString(Constants.GRAPH_FIELD_SEP),
                    "manual_contribution" to (existing.hasManualContribution() || edge.hasManualContribution()).toString(),
                )
        )
        val vectorId = relationshipsVdb.relationVectorId(target, other)
        graph.upsertEdge(target, other, redirected)
        relationshipsVdb.upsert(
            mapOf(
                vectorId to
                    mapOf(
                        "content" to "${redirected["keywords"].orEmpty()}\t$target\n$other\n${redirected["description"].orEmpty()}",
                        "src_id" to target,
                        "tgt_id" to other,
                        "source_id" to redirected.getValue("source_id"),
                        "weight" to weight,
                    ),
            ),
        )
        relationshipsVdb.deleteRelationVectors(target, other, keep = vectorId)
    }

    graph.indexDoneCallback()
    indexRedirectTarget(target, data)
    relationshipsVdb.indexDoneCallback()
    entitiesVdb.deleteEntity(source)
    relationshipsVdb.deleteEntityRelation(source)
    entitiesVdb.indexDoneCallback()
    relationshipsVdb.indexDoneCallback()
    // Source graph records carry attribution until destination graph and vectors commit.
    graphMutations.upsert(mapOf(checkpoint to mapOf("retired" to retiring, "source_digest" to graphRecordDigest(original))))
    graphMutations.indexDoneCallback()
    graph.deleteNode(source)
    graph.indexDoneCallback()
    entityChunks.delete(listOf(source))
    relationChunks.delete(retiring)
    entityChunks.indexDoneCallback()
    relationChunks.indexDoneCallback()
}

private fun graphRecordDigest(record: Map<String, String>): String =
    computeMd5(Json.encodeToString<Map<String, String>>(record.toSortedMap()))

private suspend fun ApplicationCall.respondGraphMutation(response: Map<String, Any?>) {
    respond(Json.encodeToJsonElement(AnyValueSerializer, response))
}
