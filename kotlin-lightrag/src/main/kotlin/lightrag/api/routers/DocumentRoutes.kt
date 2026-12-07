package lightrag.api.routers

import io.github.oshai.kotlinlogging.KotlinLogging
import io.ktor.http.HttpStatusCode
import io.ktor.http.content.PartData
import io.ktor.http.content.forEachPart
import io.ktor.server.application.Application
import io.ktor.server.application.call
import io.ktor.server.request.receive
import io.ktor.server.request.receiveMultipart
import io.ktor.server.response.respond
import io.ktor.server.routing.delete
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.route
import io.ktor.server.routing.routing
import io.ktor.utils.io.readBuffer
import kotlinx.coroutines.CancellationException
import kotlinx.io.readByteArray
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import lightrag.core.LightRAG
import lightrag.parser.DocumentParser

/**
 * Represents the request body for inserting a single text document.
 * @property text The text content to be inserted.
 * @property fileSource Optional source identifier for the text.
 */
@Serializable
data class InsertTextRequest(
    val text: String,
    @SerialName("file_source") val fileSource: String? = null,
)

/**
 * Represents the request body for inserting multiple text documents.
 * @property texts A list of text contents to be inserted.
 * @property fileSources Optional list of source identifiers for the texts.
 */
@Serializable
data class InsertTextsRequest(
    val texts: List<String>,
    @SerialName("file_sources") val fileSources: List<String>? = null,
)

/**
 * Represents the response after an insert operation.
 * @property status The status of the operation (e.g., "success").
 * @property message A descriptive message about the outcome.
 * @property trackId A unique tracking ID for the operation.
 */
@Serializable
data class InsertResponse(
    val status: String,
    val message: String,
    @SerialName("track_id") val trackId: String,
)

/**
 * Represents the request body for deleting documents.
 * @property docIds A list of document IDs to be deleted.
 */
@Serializable
data class DeleteDocRequest(
    @SerialName("doc_ids") val docIds: List<String>,
)

/**
 * Configures the document-related routes for the Ktor application.
 *
 * This function sets up endpoints for uploading, inserting, and deleting text documents,
 * as well as checking the processing status.
 *
 * @param rag The LightRAG instance to be used for document operations.
 */
fun Application.configureDocumentRoutes(
    rag: LightRAG,
    parser: DocumentParser = DocumentParser(),
) {
    val uploadLimit = 20L * 1024 * 1024
    routing {
        route("/documents") {
            post("/upload") {
                try {
                    var upload: Pair<String, ByteArray>? = null
                    call.receiveMultipart(formFieldLimit = uploadLimit + 1).forEachPart { part ->
                        try {
                            if (part is PartData.FileItem) {
                                require(upload == null) { "Upload exactly one file" }
                                val fileName =
                                    part.originalFileName
                                        .orEmpty()
                                        .substringAfterLast('/')
                                        .substringAfterLast('\\')
                                require(fileName.isNotBlank()) { "File name is missing" }
                                val bytes = part.provider().readBuffer(uploadLimit + 1).readByteArray()
                                if (bytes.size > uploadLimit) throw UploadTooLargeException()
                                upload = fileName to bytes
                            }
                        } finally {
                            part.release()
                        }
                    }
                    val (name, bytes) = requireNotNull(upload) { "A multipart file is required" }
                    val content = parser.parse(name, bytes, call.request.queryParameters["engine"])
                    val trackId = rag.insert(content, name)
                    call.respond(InsertResponse("success", "File accepted", trackId))
                } catch (e: Exception) {
                    val multipartLimit =
                        e.message.orEmpty().let {
                            it.startsWith("Limit of ${uploadLimit + 1} bytes exceeded while searching for") ||
                                it.startsWith("Multipart content length exceeds limit ")
                        }
                    when {
                        e is UploadTooLargeException || (e is java.io.IOException && multipartLimit) -> {
                            call.respond(HttpStatusCode.PayloadTooLarge, mapOf("status" to "error", "message" to "File exceeds 20 MiB"))
                        }

                        e is IllegalArgumentException -> {
                            call.respond(HttpStatusCode.BadRequest, mapOf("status" to "error", "message" to e.message.orEmpty()))
                        }

                        else -> {
                            throw e
                        }
                    }
                }
            }

            post("/text") {
                val request = call.receive<InsertTextRequest>()
                if (request.text.isBlank()) {
                    call.respond(
                        HttpStatusCode.BadRequest,
                        mapOf("status" to "error", "message" to "text cannot be blank"),
                    )
                    return@post
                }
                runCatching { rag.insert(request.text, request.fileSource) }
                    .onSuccess { trackId ->
                        call.respond(InsertResponse("success", "Text received", trackId))
                    }.onFailure {
                        call.respond(
                            HttpStatusCode.InternalServerError,
                            mapOf("status" to "error", "message" to (it.message ?: "insert failed")),
                        )
                    }
            }

            post("/texts") {
                val request = call.receive<InsertTextsRequest>()
                if (request.texts.isEmpty() || request.texts.any { it.isBlank() }) {
                    call.respond(
                        HttpStatusCode.BadRequest,
                        mapOf("status" to "error", "message" to "texts cannot be empty or blank"),
                    )
                    return@post
                }
                runCatching { rag.insert(request.texts, request.fileSources) }
                    .onSuccess { trackId ->
                        call.respond(InsertResponse("success", "Texts received", trackId))
                    }.onFailure {
                        call.respond(
                            HttpStatusCode.InternalServerError,
                            mapOf("status" to "error", "message" to (it.message ?: "insert failed")),
                        )
                    }
            }

            post("/reprocess_failed") {
                val request = call.receive<DeleteDocRequest>()
                try {
                    call.respond(mapOf("retried_doc_ids" to rag.retryFailedDocuments(request.docIds.toSet())))
                } catch (failure: lightrag.services.DocumentRetryException) {
                    logger.error(failure) { "Document retry failed" }
                    call.respond(
                        HttpStatusCode.InternalServerError,
                        RetryFailureResponse(
                            status = "error",
                            message = checkNotNull(failure.message),
                            attemptedDocIds = failure.statuses.keys,
                            completedDocIds = failure.statuses.filterValues { it == "processed" }.keys,
                            failedDocIds = failure.statuses.filterValues { it == "failed" }.keys,
                            pendingDocIds = failure.statuses.filterValues { it == "pending" }.keys,
                            documentStatuses = failure.statuses,
                        ),
                    )
                }
            }

            get("/status_counts") {
                call.respond(rag.getProcessingStatus())
            }

            delete("/delete_document") {
                val request = call.receive<DeleteDocRequest>()
                val result =
                    request.docIds.map { id ->
                        try {
                            rag.deleteByDocId(id)
                        } catch (cancelled: CancellationException) {
                            throw cancelled
                        } catch (failure: Exception) {
                            logger.error(failure) { "Deletion failed for document $id" }
                            mapOf("status" to "error", "doc_id" to id, "message" to "Document deletion failed")
                        }
                    }
                val code =
                    when {
                        result.any { it["status"] == "error" } -> HttpStatusCode.InternalServerError
                        result.any { it["status"] == "conflict" } -> HttpStatusCode.Conflict
                        result.isNotEmpty() && result.all { it["status"] == "not_found" } -> HttpStatusCode.NotFound
                        else -> HttpStatusCode.OK
                    }
                call.respond(code, result)
            }

            delete("/drop") {
                val result = rag.storageManager.drop()
                call.respond(result)
            }
        }
    }
}

private val logger = KotlinLogging.logger {}

private class UploadTooLargeException : RuntimeException()

@Serializable
private data class RetryFailureResponse(
    val status: String,
    val message: String,
    @SerialName("attempted_doc_ids") val attemptedDocIds: Set<String>,
    @SerialName("completed_doc_ids") val completedDocIds: Set<String>,
    @SerialName("failed_doc_ids") val failedDocIds: Set<String>,
    @SerialName("pending_doc_ids") val pendingDocIds: Set<String>,
    @SerialName("document_statuses") val documentStatuses: Map<String, String?>,
)
