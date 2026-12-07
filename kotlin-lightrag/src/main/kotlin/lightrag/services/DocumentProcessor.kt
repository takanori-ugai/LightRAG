package lightrag.services

import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext
import lightrag.core.types.DocProcessingStatus
import lightrag.core.types.DocStatus
import lightrag.operate.ChunkingResult
import lightrag.operate.GraphMergeText
import lightrag.operate.chunkingByTokenSize
import lightrag.operate.extractEntities
import lightrag.operate.mergeNodesAndEdges
import lightrag.utils.computeMd5

private val logger = KotlinLogging.logger {}

/**
 * Orchestrates ingest-time processing steps: chunking documents, persisting chunks, and merging entities/relations.
 * Uses the injected tokenizer/decoder and storages provided by [StorageManager].
 */
class DocumentProcessor(
    private val storageManager: StorageManager,
    private val globalConfig: Map<String, Any?>,
    private val tokenizer: (String) -> List<Int>,
    private val decoder: (List<Int>) -> String,
) {
    companion object {
        private const val DEFAULT_CHUNK_TOKEN_SIZE = 1200
        private const val DEFAULT_CHUNK_OVERLAP_TOKEN_SIZE = 100
    }

    /**
     * Processes all pending documents by chunking them, storing chunks, and updating the graph/vector stores.
     */
    suspend fun pipelineProcessEnqueueDocuments(selectedIds: Set<String>? = null) {
        val pendingDocs = storageManager.docStatusStorage.getDocsByStatus(DocStatus.PENDING)
        if (pendingDocs.isEmpty()) return

        val chunkTokenSize = globalConfig["chunk_token_size"] as? Int ?: DEFAULT_CHUNK_TOKEN_SIZE
        val chunkOverlapTokenSize =
            globalConfig["chunk_overlap_token_size"] as? Int ?: DEFAULT_CHUNK_OVERLAP_TOKEN_SIZE

        var persistenceFailure: Exception? = null
        pendingDocs.forEach { (docId, status) ->
            if (selectedIds != null && docId !in selectedIds) return@forEach
            try {
                processDocument(docId, status, chunkTokenSize, chunkOverlapTokenSize)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                val first = persistenceFailure
                if (first == null) {
                    persistenceFailure = e
                } else if (first !== e) {
                    first.addSuppressed(e)
                }
            }
        }
        persistenceFailure?.let { throw it }
    }

    private suspend fun processDocument(
        docId: String,
        status: DocProcessingStatus,
        chunkTokenSize: Int,
        chunkOverlapTokenSize: Int,
    ) {
        var extracting = false
        var processing = false
        try {
            val doc = storageManager.fullDocs.getById(docId)
            if (doc?.manifest()?.graphPurged == true) return
            processing = true
            storageManager.docStatusStorage.upsert(mapOf(docId to mapOf("status" to DocStatus.PROCESSING.value)))
            storageManager.docStatusStorage.indexDoneCallback()
            val content = fetchContentOrFail(docId, doc) ?: return
            val chunks = chunkDocument(content, chunkTokenSize, chunkOverlapTokenSize)
            checkNotNull(doc)
            // Reuse the write-ahead contribution records on retry. Re-extraction could
            // omit an object from an earlier partial graph write.
            val previous = doc.manifest() ?: DocumentManifest(emptyList())
            val chunksData = buildChunksData(chunks, docId, status.filePath, previous.positionalChunkIds)
            val hashes = if (previous.positionalChunkIds) chunkHashes(chunksData) else emptyList()
            val manifest =
                if (previous.chunks.isEmpty() && !previous.extractionComplete) {
                    previous.copy(chunks = chunksData.keys.toList(), chunkHashes = hashes)
                } else {
                    previous
                }
            validateChunkLayout(docId, manifest, chunksData)
            storageManager.writeManifest(docId, doc, manifest)
            persistChunks(chunksData, status)
            storageManager.textChunks.indexDoneCallback()
            val extracted =
                if (manifest.extractionComplete || manifest.nodes.isNotEmpty() || manifest.edges.isNotEmpty()) {
                    manifest
                } else {
                    extracting = true
                    val (nodes, edges) = extractEntities(chunksData, globalConfig, tokenizer)
                    extracting = false
                    manifest.copy(nodes = nodes, edges = edges, extractionComplete = true).also {
                        storageManager.writeManifest(docId, doc, it)
                    }
                }
            storageManager.writeRecoveryAnchors(docId, extracted)
            if (extracted.graphMutationStarted != true) {
                storageManager.writeManifest(docId, doc, extracted.copy(graphMutationStarted = true))
            }
            mergeExtractedEntities(extracted)
            storageManager.persist()
            storageManager.docStatusStorage.upsert(mapOf(docId to mapOf("status" to DocStatus.PROCESSED.value)))
            storageManager.docStatusStorage.indexDoneCallback()
        } catch (e: CancellationException) {
            if (processing) {
                withContext(NonCancellable) {
                    runCatching {
                        if (storageManager.docStatusStorage.getById(docId)?.get("status") == DocStatus.PROCESSING.value) {
                            handleProcessingError(docId, e)
                        }
                    }.exceptionOrNull()?.takeIf { it !== e }?.let(e::addSuppressed)
                }
            }
            throw e
        } catch (e: Exception) {
            try {
                handleProcessingError(docId, e)
            } catch (checkpoint: CancellationException) {
                throw checkpoint
            } catch (checkpoint: Exception) {
                if (checkpoint !== e) e.addSuppressed(checkpoint)
                throw e
            }
            if (!extracting) throw e
        }
    }

    private suspend fun fetchContentOrFail(
        docId: String,
        docData: Map<String, Any>?,
    ): String? {
        val content = docData?.get("content") as? String
        if (content != null) return content

        val msg = "Doc content missing for $docId"
        logger.warn { msg }
        storageManager.docStatusStorage.upsert(
            mapOf(
                docId to
                    mapOf(
                        "status" to DocStatus.FAILED.value,
                        "error_msg" to msg,
                    ),
            ),
        )
        // Clean up the orphaned status so we don't retry endlessly.
        storageManager.docStatusStorage.delete(listOf(docId))
        storageManager.fullDocs.delete(listOf(docId))
        return null
    }

    private fun chunkDocument(
        content: String,
        chunkTokenSize: Int,
        chunkOverlapTokenSize: Int,
    ) = chunkingByTokenSize(
        tokenizer = tokenizer,
        decoder = decoder,
        content = content,
        chunkTokenSize = chunkTokenSize,
        chunkOverlapTokenSize = chunkOverlapTokenSize,
    )

    private fun buildChunksData(
        chunks: List<ChunkingResult>,
        docId: String,
        filePath: String,
        positionalIds: Boolean,
    ): MutableMap<String, Map<String, Any>> {
        val chunksData = mutableMapOf<String, Map<String, Any>>()
        chunks.forEach { chunk ->
            val chunkId =
                if (positionalIds) {
                    "$docId-chunk-${chunk.chunkOrderIndex.toString().padStart(3, '0')}"
                } else {
                    computeMd5("$docId:${chunk.chunkOrderIndex}:${chunk.content}")
                }
            chunksData[chunkId] =
                mapOf(
                    "content" to chunk.content,
                    "full_doc_id" to docId,
                    "chunk_order_index" to chunk.chunkOrderIndex.toString(),
                    "tokens" to chunk.tokens.toString(),
                    "file_path" to (filePath.ifBlank { "unknown_source" }),
                )
        }
        return chunksData
    }

    private suspend fun persistChunks(
        chunksData: Map<String, Map<String, Any>>,
        status: DocProcessingStatus,
    ) {
        storageManager.textChunks.upsert(chunksData)
        val chunksVdbData =
            chunksData.mapValues { (_, v) ->
                mapOf(
                    "content" to v["content"]!!,
                    "full_doc_id" to v["full_doc_id"]!!,
                    "file_path" to status.filePath.ifBlank { "unknown_source" },
                )
            }
        storageManager.chunksVdb.upsert(chunksVdbData)
    }

    internal fun validateRecoveryLayout(
        docId: String,
        doc: Map<String, Any>,
    ) {
        val content = checkNotNull(doc["content"] as? String) { "Document content is missing for $docId" }
        val manifest = doc.manifest() ?: return
        if (manifest.chunks.isEmpty()) return
        val chunks =
            chunkDocument(
                content,
                globalConfig["chunk_token_size"] as? Int ?: DEFAULT_CHUNK_TOKEN_SIZE,
                globalConfig["chunk_overlap_token_size"] as? Int ?: DEFAULT_CHUNK_OVERLAP_TOKEN_SIZE,
            )
        validateChunkLayout(docId, manifest, buildChunksData(chunks, docId, "", manifest.positionalChunkIds))
    }

    private fun validateChunkLayout(
        docId: String,
        manifest: DocumentManifest,
        chunks: Map<String, Map<String, Any>>,
    ) {
        val hashesMatch = !manifest.positionalChunkIds || manifest.chunkHashes == chunkHashes(chunks)
        check(manifest.chunks == chunks.keys.toList() && hashesMatch) { "Chunk configuration changed for $docId" }
    }

    private fun chunkHashes(chunks: Map<String, Map<String, Any>>): List<String> =
        chunks.values.map { computeMd5(it.getValue("content") as String) }

    private suspend fun mergeExtractedEntities(manifest: DocumentManifest) {
        val mergeText = GraphMergeText(globalConfig, tokenizer)
        mergeNodesAndEdges(
            nodes = manifest.nodes,
            edges = manifest.edges,
            knowledgeGraphInst = storageManager.chunkEntityRelationGraph,
            entitiesVdb = storageManager.entitiesVdb,
            relationshipsVdb = storageManager.relationshipsVdb,
            entityChunks = storageManager.entityChunks,
            relationChunks = storageManager.relationChunks,
            sourceLimits = storageManager.sourceLimits,
            describe = mergeText::describe,
            embeddingContent = mergeText::forEmbedding,
        )
    }

    private suspend fun handleProcessingError(
        docId: String,
        e: Exception,
    ) {
        logger.error(e) { "Document processing failed for $docId" }
        storageManager.docStatusStorage.upsert(
            mapOf(
                docId to
                    mapOf(
                        "status" to DocStatus.FAILED.value,
                        "error_msg" to (e.message ?: "Unknown error"),
                    ),
            ),
        )
        storageManager.docStatusStorage.indexDoneCallback()
    }
}
