package lightrag.services

import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.sync.withLock
import lightrag.core.types.DocStatus
import lightrag.operate.GraphMergeText
import lightrag.utils.generateTrackId
import java.time.Instant

private val logger = KotlinLogging.logger {}

/**
 * Handles ingesting documents into LightRAG by tracking status and delegating processing to [DocumentProcessor].
 */
class IngestionService(
    private val storageManager: StorageManager,
    private val globalConfig: Map<String, Any?>,
    private val tokenizer: (String) -> List<Int>,
    private val decoder: (List<Int>) -> String,
) {
    private val documentProcessor =
        DocumentProcessor(
            storageManager = storageManager,
            globalConfig = globalConfig,
            tokenizer = tokenizer,
            decoder = decoder,
        )

    companion object {
        private const val SUMMARY_PREVIEW_LENGTH = 100
    }

    /**
     * Inserts a single document.
     * @param input The document to insert.
     * @param fileSource The source of the file.
     * @return A track ID for the insertion.
     */
    suspend fun insert(
        input: String,
        fileSource: String? = null,
    ): String {
        val fileSources = fileSource?.let { listOf(it) }
        return insert(listOf(input), fileSources)
    }

    /**
     * Inserts multiple documents.
     * @param input The documents to insert.
     * @param fileSources The sources of the files.
     * @return A track ID for the insertion.
     */
    suspend fun insert(
        input: List<String>,
        fileSources: List<String>? = null,
    ): String =
        storageManager.documentWriteLock.withLock {
            val trackId = generateTrackId("insert")
            val recordedTrack = pipelineEnqueueDocuments(input, trackId, fileSources)
            documentProcessor.pipelineProcessEnqueueDocuments()
            recordedTrack
        }

    /** Grants one retry to each selected failed document. */
    suspend fun retryFailedDocuments(docIds: Set<String>): Set<String> =
        storageManager.documentWriteLock.withLock {
            val failed = storageManager.docStatusStorage.getDocsByStatus(DocStatus.FAILED)
            val pending = storageManager.docStatusStorage.getDocsByStatus(DocStatus.PENDING)
            val retryable =
                docIds.intersect(failed.keys + pending.keys).filterTo(mutableSetOf()) { id ->
                    val doc = storageManager.fullDocs.getById(id)
                    doc != null && doc.manifest()?.graphPurged != true
                }
            if (retryable.isNotEmpty()) {
                try {
                    val reset = retryable.intersect(failed.keys)
                    storageManager.docStatusStorage.upsert(
                        reset.associateWith { mapOf("status" to DocStatus.PENDING.value, "error_msg" to "") },
                    )
                    storageManager.docStatusStorage.indexDoneCallback()
                    documentProcessor.pipelineProcessEnqueueDocuments(retryable)
                } catch (failure: CancellationException) {
                    throw failure
                } catch (failure: Exception) {
                    val statuses =
                        retryable.associateWith { id ->
                            try {
                                storageManager.docStatusStorage.getById(id)?.get("status") as? String
                            } catch (cancelled: CancellationException) {
                                throw cancelled
                            } catch (lookupFailure: Exception) {
                                if (lookupFailure !== failure) failure.addSuppressed(lookupFailure)
                                null
                            }
                        }
                    throw DocumentRetryException(statuses, failure)
                }
            }
            retryable
        }

    private suspend fun pipelineEnqueueDocuments(
        input: List<String>,
        trackId: String,
        filePaths: List<String>? = null,
    ): String {
        val uniqueContent = collectUniqueContent(input, filePaths)
        val uniqueNewDocIds = storageManager.docStatusStorage.filterKeys(uniqueContent.keys)

        val newDocs = buildNewDocs(uniqueContent, uniqueNewDocIds, trackId)
        if (newDocs.isEmpty()) {
            // A duplicate-only batch has no new processing run.
            val tracks = storageManager.docStatusStorage.getByIds(uniqueContent.keys.toList())
            return tracks.firstNotNullOfOrNull { (it["track_id"] as? String)?.takeIf(String::isNotBlank) }.orEmpty()
        }

        saveNewDocuments(uniqueContent, uniqueNewDocIds, newDocs)

        return trackId
    }

    private fun collectUniqueContent(
        input: List<String>,
        filePaths: List<String>?,
    ): Map<String, Pair<String, String>> {
        val effectiveFilePaths =
            input.mapIndexed { index, _ ->
                filePaths?.getOrNull(index)
                    ?: filePaths?.lastOrNull()
                    ?: "unknown_source"
            }
        val uniqueContent = mutableMapOf<String, Pair<String, String>>()
        for (i in input.indices) {
            val content = input[i]
            val path = effectiveFilePaths[i]
            val md5 = lightrag.utils.computeMd5(content)
            uniqueContent[md5] = content to path
        }
        return uniqueContent
    }

    private fun buildNewDocs(
        uniqueContent: Map<String, Pair<String, String>>,
        uniqueNewDocIds: Set<String>,
        trackId: String,
    ): MutableMap<String, Map<String, Any>> {
        val newDocs = mutableMapOf<String, Map<String, Any>>()
        uniqueNewDocIds.forEach { docId ->
            val (content, path) = uniqueContent[docId]!!
            newDocs[docId] =
                mapOf(
                    "status" to DocStatus.PENDING.value,
                    "content_summary" to (content.take(SUMMARY_PREVIEW_LENGTH) + "..."),
                    "content_length" to content.length.toString(),
                    "created_at" to Instant.now().toString(),
                    "updated_at" to Instant.now().toString(),
                    "file_path" to path,
                    "track_id" to trackId,
                )
        }
        return newDocs
    }

    private suspend fun saveNewDocuments(
        uniqueContent: Map<String, Pair<String, String>>,
        uniqueNewDocIds: Set<String>,
        newDocs: Map<String, Map<String, Any>>,
    ) {
        val fullDocsData =
            uniqueNewDocIds.associateWith { docId ->
                val (content, path) = uniqueContent[docId]!!
                mapOf("content" to content, "file_path" to path).withManifest(
                    DocumentManifest(emptyList(), graphMutationStarted = false, positionalChunkIds = true),
                )
            }
        storageManager.fullDocs.upsert(fullDocsData)
        storageManager.fullDocs.indexDoneCallback()
        storageManager.docStatusStorage.upsert(newDocs)
        storageManager.docStatusStorage.indexDoneCallback()
    }

    /**
     * Rebuilds the derived storage if it is empty.
     */
    suspend fun rebuildDerivedStorageIfEmpty() =
        storageManager.documentWriteLock.withLock {
            val processedDocs =
                storageManager.docStatusStorage.getDocsByStatus(DocStatus.PROCESSED).keys.filter { docId ->
                    storageManager.fullDocs
                        .getById(docId)
                        ?.manifest()
                        ?.graphPurged != true
                }
            val graphEmpty = storageManager.chunkEntityRelationGraph.getAllNodes().isEmpty()
            val chunksEmpty = storageManager.textChunks.isEmpty()

            if (processedDocs.isEmpty() || (!graphEmpty && !chunksEmpty)) {
                return@withLock
            }

            for (docId in processedDocs) {
                val doc = checkNotNull(storageManager.fullDocs.getById(docId)) { "Document $docId is missing" }
                documentProcessor.validateRecoveryLayout(docId, doc)
            }

            // Replay saved contributions without clearing stores. Existing manual records
            // and data in stores unaffected by the loss remain available.
            logger.warn { "Derived stores incomplete. Replaying processed documents from persisted full_docs." }

            // Mark processed docs back to pending and re-run pipeline
            val resetStatuses =
                processedDocs.associateWith {
                    mapOf(
                        "status" to DocStatus.PENDING.value,
                        "updated_at" to Instant.now().toString(),
                    )
                }
            storageManager.docStatusStorage.upsert(resetStatuses)
            storageManager.docStatusStorage.indexDoneCallback()
            documentProcessor.pipelineProcessEnqueueDocuments()
        }

    /**
     * Gets the processing status of the documents.
     * @return A map of the status counts.
     */
    suspend fun getProcessingStatus(): Map<String, Int> = storageManager.docStatusStorage.getStatusCounts()

    /**
     * Deletes a document by its ID.
     * @param docId The ID of the document to delete.
     * @return A map of the status.
     */
    suspend fun deleteByDocId(docId: String): Map<String, String> =
        storageManager.documentWriteLock.withLock { storageManager.purgeDocument(docId, GraphMergeText(globalConfig, tokenizer)) }
}

internal class DocumentRetryException(
    val statuses: Map<String, String?>,
    cause: Exception,
) : IllegalStateException("Document retry failed during scheduling or processing", cause)
