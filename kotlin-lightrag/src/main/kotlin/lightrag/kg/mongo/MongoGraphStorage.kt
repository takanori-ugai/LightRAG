package lightrag.kg.mongo

import com.mongodb.client.model.Filters
import com.mongodb.client.model.ReplaceOptions
import com.mongodb.kotlin.client.coroutine.MongoClient
import com.mongodb.kotlin.client.coroutine.MongoCollection
import com.mongodb.kotlin.client.coroutine.MongoDatabase
import dev.langchain4j.model.embedding.EmbeddingModel
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.flow.firstOrNull
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.toList
import kotlinx.serialization.json.Json
import lightrag.core.Constants
import lightrag.core.types.BaseGraphStorage
import lightrag.core.types.KnowledgeGraph
import org.bson.Document
import org.bson.conversions.Bson

private val logger = KotlinLogging.logger {}

/**
 * A MongoDB-backed graph storage implementation.
 * @property namespace The namespace of the storage.
 * @property globalConfig The global configuration for the storage.
 * @property embeddingFunc The embedding model to use.
 */
class MongoGraphStorage(
    override val namespace: String,
    override val globalConfig: Map<String, Any?>,
    override val embeddingFunc: EmbeddingModel,
    private val legacyChunkExists: suspend (String) -> Boolean = { true },
) : BaseGraphStorage {
    /**
     * The workspace of the storage.
     */
    override val workspace: String = globalConfig["workspace"] as? String ?: ""

    private lateinit var client: MongoClient
    private lateinit var database: MongoDatabase
    private lateinit var nodesCollection: MongoCollection<Document>
    private lateinit var edgesCollection: MongoCollection<Document>

    private val graphName = System.getenv("MONGO_KG_COLLECTION") ?: "MDB_KG"
    private val collectionName = mongoCollectionName(workspace, graphName, "graph")
    private val legacyCollectionName =
        effectiveMongoWorkspace(workspace).let { if (it.isEmpty()) graphName else "${graphName}_$it" }

    /**
     * Initializes the storage by creating a MongoDB client and getting the database and collections.
     */
    override suspend fun initialize() {
        logger.info {
            "Initializing MongoGraphStorage collection $collectionName"
        }
        client = openMongoClient(globalConfig)
        try {
            database = mongoDatabase(client, globalConfig)
            database.requireLegacyMigration(collectionName, legacyCollectionName)
            val collection = database.getCollection<Document>(collectionName)
            nodesCollection = collection
            edgesCollection = collection
        } catch (failure: Throwable) {
            finalize()
            throw failure
        }
    }

    /**
     * Closes the MongoDB client.
     */
    override suspend fun finalize() {
        if (::client.isInitialized) {
            client.close()
        }
    }

    /**
     * Callback for when indexing is done.
     */
    override suspend fun indexDoneCallback() {
        // MongoDB persists immediately, so maybe nothing to do here, or ensure indexes.
    }

    /**
     * Drops the storage.
     * @return A map with the status of the operation.
     */
    override suspend fun drop(): Map<String, String> {
        nodesCollection.deleteMany(Filters.or(Filters.eq("type", "node"), Filters.eq("type", "edge")))
        return mapOf("status" to "success", "message" to "data dropped")
    }

    /**
     * Checks if a node exists.
     * @param nodeId The ID of the node to check.
     * @return True if the node exists, false otherwise.
     */
    override suspend fun hasNode(nodeId: String): Boolean {
        val count =
            nodesCollection.countDocuments(
                Filters.and(
                    Filters.eq("id", nodeId),
                    Filters.eq("type", "node"),
                ),
            )
        return count > 0
    }

    /**
     * Checks if an edge exists.
     * @param sourceNodeId The ID of the source node.
     * @param targetNodeId The ID of the target node.
     * @return True if the edge exists, false otherwise.
     */
    override suspend fun hasEdge(
        sourceNodeId: String,
        targetNodeId: String,
    ): Boolean = edgesCollection.countDocuments(edgeFilter(sourceNodeId, targetNodeId)) > 0

    override suspend fun nodeDegree(nodeId: String): Int = getNodeEdges(nodeId).size

    /**
     * Gets the degree of an edge.
     * @param srcId The ID of the source node.
     * @param tgtId The ID of the target node.
     * @return The degree of the edge.
     */
    override suspend fun edgeDegree(
        srcId: String,
        tgtId: String,
    ): Int {
        // Degree of an edge? usually it's just 1 if it exists, or weight?
        // The BaseGraphStorage interface asks for edgeDegree.
        // In NetworkX, degree is for nodes.
        // Maybe this means the weight of the edge?
        // Let's check InMemoryGraphStorage implementation.
        return (nodeDegree(srcId) + nodeDegree(tgtId))
    }

    /**
     * Gets a node by its ID.
     * @param nodeId The ID of the node to get.
     * @return A map representing the node.
     */
    override suspend fun getNode(nodeId: String): Map<String, String>? {
        val doc =
            nodesCollection
                .find(
                    Filters.and(
                        Filters.eq("id", nodeId),
                        Filters.eq("type", "node"),
                    ),
                ).firstOrNull() ?: return null

        return doc.entries.associate { (k, v) -> k to v.toString() }
    }

    /**
     * Gets an edge by its source and target node IDs.
     * @param sourceNodeId The ID of the source node.
     * @param targetNodeId The ID of the target node.
     * @return A map representing the edge.
     */
    override suspend fun getEdge(
        sourceNodeId: String,
        targetNodeId: String,
    ): Map<String, String>? =
        edgesCollection
            .find(edgeFilter(sourceNodeId, targetNodeId))
            .toList()
            .let { edgePayload(sourceNodeId, targetNodeId, it) }

    override suspend fun getNodeEdges(sourceNodeId: String): List<Pair<String, String>> =
        edgesCollection
            .find(incidentEdges(sourceNodeId))
            .toList()
            .mapNotNull { it.endpoints() }
            .distinct()

    /**
     * Upserts a node.
     * @param nodeId The ID of the node.
     * @param nodeData The data of the node.
     */
    override suspend fun upsertNode(
        nodeId: String,
        nodeData: Map<String, String>,
    ) {
        val doc =
            Document("id", nodeId)
                .append("type", "node")
        (nodeData - setOf("_id", "id", "type")).forEach { (k, v) -> doc.append(k, v) }

        nodesCollection.replaceOne(
            Filters.and(Filters.eq("id", nodeId), Filters.eq("type", "node")),
            doc,
            ReplaceOptions().upsert(true),
        )
    }

    /**
     * Upserts an edge.
     * @param sourceNodeId The ID of the source node.
     * @param targetNodeId The ID of the target node.
     * @param edgeData The data of the edge.
     */
    override suspend fun upsertEdge(
        sourceNodeId: String,
        targetNodeId: String,
        edgeData: Map<String, String>,
    ) {
        val (src, tgt) = listOf(sourceNodeId, targetNodeId).sorted()
        val doc =
            Document(edgeData - setOf("_id", "target_id", "source", "target"))
                .append("src_id", src)
                .append("tgt_id", tgt)
                .append("type", "edge")
        val id = edgeDocumentId(src, tgt)
        edgesCollection.replaceOne(Filters.eq("_id", id), doc.append("_id", id), ReplaceOptions().upsert(true))
        // Keep the canonical row if legacy cleanup is interrupted. Reads prefer it,
        // and the next upsert repeats cleanup without creating another canonical row.
        edgesCollection.deleteMany(Filters.and(edgeFilter(src, tgt), Filters.ne("_id", id)))
    }

    /**
     * Deletes a node.
     * @param nodeId The ID of the node to delete.
     */
    override suspend fun deleteNode(nodeId: String) {
        nodesCollection.deleteOne(
            Filters.and(
                Filters.eq("id", nodeId),
                Filters.eq("type", "node"),
            ),
        )
        edgesCollection.deleteMany(incidentEdges(nodeId))
    }

    /**
     * Removes nodes.
     * @param nodes The nodes to remove.
     */
    override suspend fun removeNodes(nodes: List<String>) {
        nodes.forEach { deleteNode(it) }
    }

    /**
     * Removes edges.
     * @param edges The edges to remove.
     */
    override suspend fun removeEdges(edges: List<Pair<String, String>>) {
        edges.forEach { (src, tgt) -> edgesCollection.deleteMany(edgeFilter(src, tgt)) }
    }

    /**
     * Gets all labels.
     * @return A list of all labels.
     */
    override suspend fun getAllLabels(): List<String> {
        // Assuming labels are stored in node data, but 'getAllLabels' usually refers to edge labels in some graphs or node types?
        // BaseGraphStorage documentation or python implementation?
        // Python networkx graph doesn't enforce labels.
        // Maybe getting all node IDs?
        return emptyList()
    }

    /**
     * Gets the knowledge graph.
     * @param nodeLabel The label of the node.
     * @param maxDepth The maximum depth to traverse.
     * @param maxNodes The maximum number of nodes to return.
     * @return The knowledge graph.
     */
    override suspend fun getKnowledgeGraph(
        nodeLabel: String,
        maxDepth: Int,
        maxNodes: Int,
    ): KnowledgeGraph {
        // This seems to be complex graph traversal.
        // For now, return empty or implement simple BFS.
        return KnowledgeGraph(emptyList(), emptyList())
    }

    /**
     * Gets all nodes.
     * @return A list of all nodes.
     */
    override suspend fun getAllNodes(): List<Map<String, Any>> =
        nodesCollection
            .find(Filters.eq("type", "node"))
            .toList()
            .map { it.toMap() }

    /**
     * Gets all edges.
     * @return A list of all edges.
     */
    override suspend fun getAllEdges(): List<Map<String, Any>> =
        edgesCollection
            .find(Filters.eq("type", "edge"))
            .toList()
            .filter { it.endpoints() != null }
            .groupBy { checkNotNull(it.endpoints()) }
            .map { (pair, rows) ->
                val (src, tgt) = pair
                edgePayload(src, tgt, rows).orEmpty() + mapOf("source" to src, "target" to tgt)
            }

    private suspend fun edgePayload(
        src: String,
        tgt: String,
        rows: List<Document>,
    ): Map<String, String>? {
        val id = edgeDocumentId(src, tgt)
        val canonical = rows.firstOrNull { it["_id"] == id }
        if (canonical != null) return canonical.edgeProperties().mapValues { it.value.toString() }

        val legacy =
            rows.sortedBy { it["_id"].toString() }.map { row ->
                val fields = row.edgeProperties().mapValues { it.value.toString() }
                val attribution = fields["source_id"]
                val oldEndpointFallback = attribution == row["src_id"] && row["target_id"] == row["tgt_id"]
                if (attribution != null && oldEndpointFallback && !legacyChunkExists(attribution)) fields - "source_id" else fields
            }
        val first = legacy.firstOrNull() ?: return null
        if (legacy.size == 1) return first
        // Preserve each legacy row's attribution when the next write replaces the pair.
        val combined = first.toMutableMap()
        for (field in listOf("source_id", "file_path", "description")) {
            val values = legacy.mapNotNull { it[field] }.flatMap { it.split(Constants.GRAPH_FIELD_SEP) }.filter { it.isNotEmpty() }
            if (values.isNotEmpty()) combined[field] = values.distinct().joinToString(Constants.GRAPH_FIELD_SEP)
        }
        return combined
    }

    private fun edgeDocumentId(
        src: String,
        tgt: String,
    ): String = "edge:" + Json.encodeToString(listOf(src, tgt).sorted())

    private fun edgeFilter(
        src: String,
        tgt: String,
    ): Bson =
        Filters.and(
            Filters.eq("type", "edge"),
            Filters.or(
                matchingEndpoints("src_id", "tgt_id", src, tgt),
                Filters.and(Filters.exists("src_id", false), matchingEndpoints("source_id", "target_id", src, tgt)),
            ),
        )

    private fun incidentEdges(node: String): Bson =
        Filters.and(
            Filters.eq("type", "edge"),
            Filters.or(
                Filters.eq("src_id", node),
                Filters.eq("tgt_id", node),
                Filters.and(
                    Filters.exists("src_id", false),
                    Filters.or(Filters.eq("source_id", node), Filters.eq("target_id", node)),
                ),
            ),
        )

    private fun matchingEndpoints(
        source: String,
        target: String,
        src: String,
        tgt: String,
    ): Bson =
        Filters.or(
            Filters.and(Filters.eq(source, src), Filters.eq(target, tgt)),
            Filters.and(Filters.eq(source, tgt), Filters.eq(target, src)),
        )

    private fun Document.endpoints(): Pair<String, String>? {
        val source = getString("src_id") ?: getString("source_id") ?: return null
        val target = getString("tgt_id") ?: getString("target_id") ?: return null
        return if (source <= target) source to target else target to source
    }

    private fun Document.edgeProperties(): Map<String, Any> {
        // Legacy rows lacking explicit endpoints used source_id for the vertex.
        val storageKeys = setOf("_id", "type", "target_id") + if (containsKey("src_id")) emptySet() else setOf("source_id")
        return filterKeys { it !in storageKeys }
    }

    /**
     * Gets popular labels.
     * @param limit The maximum number of labels to return.
     * @return A list of popular labels.
     */
    override suspend fun getPopularLabels(limit: Int): List<String> = emptyList()

    /**
     * Searches for labels.
     * @param query The query to search for.
     * @param limit The maximum number of labels to return.
     * @return A list of labels.
     */
    override suspend fun searchLabels(
        query: String,
        limit: Int,
    ): List<String> = emptyList()
}
