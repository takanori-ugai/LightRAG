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
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import lightrag.core.Constants
import lightrag.core.LightRAG
import lightrag.operate.SOURCE_EDIT_ADDITIONS
import lightrag.operate.deleteRelationVectors
import lightrag.operate.entityVectorId
import lightrag.operate.hasManualContribution
import lightrag.operate.realGraphSources
import lightrag.operate.relationKey
import lightrag.operate.relationVectorId
import lightrag.operate.trackedSourcesForRecord
import lightrag.operate.updateSources
import lightrag.operate.writeSources
import lightrag.services.StorageManager
import lightrag.utils.AnyValueSerializer
import lightrag.utils.computeMd5
import java.util.UUID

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
                        val renameJournal = if (renaming) manager.graphMutations.getById(renameKey) else null
                        val targetNode = if (renaming) graph.getNode(desiredName) else null
                        val ownsTarget =
                            renameJournal?.get("publication")?.let { it == targetNode?.get(REDIRECT_PUBLICATION) } == true
                        val mergeRetired = request.allowMerge && renameJournal?.containsKey("retired") == true
                        val existing = graph.getNode(request.entityName) ?: targetNode?.takeIf { ownsTarget || mergeRetired }
                        if (existing == null) {
                            call.respond(
                                HttpStatusCode.NotFound,
                                mapOf("status" to "error", "message" to "Entity '${request.entityName}' not found"),
                            )
                            return@post
                        }

                        val targetExists = targetNode != null
                        if (targetExists && !request.allowMerge && !ownsTarget) {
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
                                val merged = checkNotNull(targetNode).toMutableMap()
                                existing.forEach { (k, v) -> merged.putIfAbsent(k, v) }
                                merged
                            } else {
                                existing.toMutableMap()
                            }
                        baseNode.putAll(request.updatedData - REDIRECT_PUBLICATION)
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
                                existing,
                                baseNode,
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
                        updated.putAll(request.updatedData - RELATION_PUBLICATION)
                        updated["manual_contribution"] =
                            (
                                existing.hasManualContribution() ||
                                    listOf("description", "keywords").any { key ->
                                        key in request.updatedData && request.updatedData[key] != existing[key]
                                    }
                            ).toString()
                        updated[RELATION_PUBLICATION] = ""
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
                            existing,
                            updated,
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
                        val data = (request.entityData - REDIRECT_PUBLICATION).toMutableMap()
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
                        rag.storageManager.createRelation(request)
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
                        val result =
                            mapOf(
                                "merged_entity" to destination,
                                "deleted_entities" to request.entitiesToChange,
                            )
                        val checkpoints = sources.indices.map { "$operation-$it" }
                        val journal = manager.graphMutations.getById(operation)
                        if (journal?.get("completed") == true) {
                            // Confirm the terminal record is durable before deleting any source checkpoint.
                            manager.graphMutations.indexDoneCallback()
                            manager.graphMutations.delete(checkpoints)
                            manager.graphMutations.indexDoneCallback()
                            if (!sources.all { graph.hasNode(it) }) return@withLock result
                            // All source names were recreated, so this is a new merge.
                        }
                        if (journal == null || journal["completed"] == true) {
                            sources.forEach { source ->
                                require(graph.hasNode(source)) { "Source entity '$source' does not exist" }
                            }
                            manager.graphMutations.upsert(mapOf(operation to mapOf("validated" to true)))
                        }
                        manager.graphMutations.indexDoneCallback()
                        sources.zip(checkpoints).forEach { (source, key) ->
                            val target = checkNotNull(graph.getNode(destination)).toMutableMap()
                            manager.redirectEntity(source, destination, target, key)
                        }
                        // Keep the terminal result so cleanup can be retried after a partial delete.
                        manager.graphMutations.upsert(mapOf(operation to mapOf("completed" to true)))
                        manager.graphMutations.indexDoneCallback()
                        manager.graphMutations.delete(checkpoints)
                        manager.graphMutations.indexDoneCallback()
                        result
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

private const val RELATION_PUBLICATION = "_lightrag_relation_publication"

private suspend fun StorageManager.createRelation(request: RelationCreateRequest): Map<String, String> {
    val src = request.sourceEntity
    val tgt = request.targetEntity
    val graph = chunkEntityRelationGraph
    val data = request.relationData.toMutableMap()
    data.remove(RELATION_PUBLICATION)
    data.remove(SOURCE_EDIT_ADDITIONS)
    data["src_id"] = src
    data["tgt_id"] = tgt
    data.putIfAbsent("source_id", "")
    data.putIfAbsent("file_path", "manual_creation")
    data["manual_contribution"] = "true"
    val sources = data["source_id"].realGraphSources()
    data["applied_source_ids"] = sources.joinToString(Constants.GRAPH_FIELD_SEP)
    data.setRelationWeight(strict = true)

    val key = relationKey(src, tgt)
    val checkpoint = computeMd5(Json.encodeToString(listOf("create-relation", key)))
    val digest = graphRecordDigest(data)
    val pending = graphMutations.getById(checkpoint)
    val existing = graph.getEdge(src, tgt)
    val pendingPublication = pending?.get("publication") as? String
    require(
        existing == null ||
            (pendingPublication != null && existing[RELATION_PUBLICATION] == pendingPublication && pending["request"] == digest),
    ) { "Relation already exists" }

    val publication = pendingPublication?.takeIf { pending["request"] == digest } ?: UUID.randomUUID().toString()
    // Stage the candidate evidence outside authoritative tracking until the edge has committed.
    graphMutations.upsert(mapOf(checkpoint to mapOf("publication" to publication, "request" to digest, "chunk_ids" to sources)))
    graphMutations.indexDoneCallback()
    val vectorId = relationshipsVdb.relationVectorId(src, tgt)
    runCatching {
        val indexed = existing ?: data
        val content = "${indexed["keywords"].orEmpty()}\t$src\n$tgt\n${indexed["description"].orEmpty()}"
        relationshipsVdb.upsert(mapOf(vectorId to mapOf("content" to content, "src_id" to src, "tgt_id" to tgt)))
        relationshipsVdb.deleteRelationVectors(src, tgt, keep = vectorId)
        relationshipsVdb.indexDoneCallback()
        val candidate =
            data + mapOf(RELATION_PUBLICATION to publication, SOURCE_EDIT_ADDITIONS to sources.joinToString(Constants.GRAPH_FIELD_SEP))
        graph.upsertEdge(src, tgt, existing ?: candidate)
        graph.indexDoneCallback()
    }.onFailure { failure ->
        withContext(NonCancellable) {
            val absent = runCatching { graph.getEdge(src, tgt) == null }
            absent.exceptionOrNull()?.takeIf { it !== failure }?.let(failure::addSuppressed)
            if (absent.getOrNull() == true) {
                runCatching {
                    relationshipsVdb.delete(listOf(vectorId))
                    relationshipsVdb.indexDoneCallback()
                }.exceptionOrNull()?.takeIf { it !== failure }?.let(failure::addSuppressed)
            }
        }
    }.getOrThrow()
    val committedSources =
        if (existing == null) sources else (relationChunks.trackedSourcesForRecord(key, existing) + sources).distinct()
    relationChunks.writeSources(key, committedSources)
    graphMutations.delete(listOf(checkpoint))
    graphMutations.indexDoneCallback()
    return data
}

private const val REDIRECT_PUBLICATION = "_lightrag_redirect_publication"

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
        val previousEdges = (journal["incident_digests"] as? List<*>)?.toSet().orEmpty()
        require(incidentRelationDigests(source).all { it in previousEdges }) {
            "Incident relations of '$source' changed while the graph redirect was pending"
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
    val recordedPublication = journal?.get("publication") as? String
    val targetExisted = destination != null && (recordedPublication == null || destination[REDIRECT_PUBLICATION] != recordedPublication)
    val publication = recordedPublication ?: UUID.randomUUID().toString()
    if (!targetExisted) data[REDIRECT_PUBLICATION] = publication
    if (recordedPublication == null) {
        graphMutations.upsert(mapOf(checkpoint to mapOf("publication" to publication)))
    }
    graphMutations.indexDoneCallback()
    val oldIds = entityChunks.trackedSourcesForRecord(source, original)
    val targetIds = if (targetExisted) entityChunks.trackedSourcesForRecord(target, destination) else emptyList()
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
                relationChunks.trackedSourcesForRecord(redirectedKey, existing) +
                    relationChunks.trackedSourcesForRecord(previousKey, edge)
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
    graphMutations.upsert(
        mapOf(
            checkpoint to
                mapOf(
                    "retired" to retiring,
                    "source_digest" to graphRecordDigest(original),
                    "incident_digests" to incidentRelationDigests(source),
                    "publication" to publication,
                ),
        ),
    )
    graphMutations.indexDoneCallback()
    graph.deleteNode(source)
    graph.indexDoneCallback()
    entityChunks.delete(listOf(source))
    relationChunks.delete(retiring)
    entityChunks.indexDoneCallback()
    relationChunks.indexDoneCallback()
}

private suspend fun StorageManager.incidentRelationDigests(source: String): List<String> {
    val graph = chunkEntityRelationGraph
    return graph.getNodeEdges(source).orEmpty().map { (src, tgt) ->
        val properties = checkNotNull(graph.getEdge(src, tgt))
        graphRecordDigest(properties + ("incident_relation" to relationKey(src, tgt)))
    }
}

private fun graphRecordDigest(record: Map<String, String>): String =
    computeMd5(Json.encodeToString<Map<String, String>>(record.toSortedMap()))

private suspend fun ApplicationCall.respondGraphMutation(response: Map<String, Any?>) {
    respond(Json.encodeToJsonElement(AnyValueSerializer, response))
}
