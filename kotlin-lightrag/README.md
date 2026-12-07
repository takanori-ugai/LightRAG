# LightRAG Kotlin (Ktor backend)

LightRAG is a Retrieval-Augmented Generation (RAG) toolkit. This Kotlin module mirrors the Python LightRAG logic with Ktor-based services and LangChain4j models.

## Environment Variables
- `OPENAI_API_KEY` – required for OpenAI models in examples.
- `NEO4J_URI` (default `bolt://localhost:7687`)
- `NEO4J_USERNAME` (default `neo4j`)
- `NEO4J_PASSWORD` (default `neo4j`)
- `NEO4J_DATABASE` (optional, defaults to Neo4j’s default database)
- `NEO4J_WORKSPACE` (optional, sets the legacy Neo4j graph label when WORKSPACE is empty)
- `NEO4J_MAX_CONNECTION_POOL_SIZE`, `NEO4J_CONNECTION_TIMEOUT`, `NEO4J_MAX_CONNECTION_LIFETIME` (optional tuning)
- `MONGO_URI` (default `mongodb://0.0.0.0:27017/?directConnection=true`), `MONGO_DATABASE` (default `LightRAG`), `MONGO_KG_COLLECTION` (default `MDB_KG`)

## Storage Engines
- Configure storages via `graphStorageName` and `vectorStorageName` when creating `LightRAG` (see example below). Defaults use in-memory variants for quick starts.
- Graph storage
  - `InMemoryGraphStorage` – default, no external services, keeps the KG in memory.
  - `Neo4jGraphStorage` – persists the KG to Neo4j; uses `NEO4J_*` settings (workspace label respects `NEO4J_WORKSPACE`, `NEO4J_DATABASE`, pool/timeout tunables).
  - `MongoGraphStorage` – stores nodes/edges in MongoDB; configure with `MONGO_URI`, `MONGO_DATABASE`, `MONGO_KG_COLLECTION`.
- Key-value / doc-status storage (used for caching, chunk/entity payloads, and doc status)
  - `JsonKVStorage` + `JsonDocStatusStorage` – default JSON files under `workingDir` (e.g., `./rag_storage/kv_store_text_chunks.json`), no external services required.
  - `Neo4jKVStorage` + `Neo4jDocStatusStorage` – persist KV/doc status in Neo4j; configure via `NEO4J_*` env vars or pass `globalConfig["neo4j"]` when constructing storages; handy for sharing caches across runs or nodes.
- Vector storage
  - `InMemoryVectorStorage` – default, in-memory vectors.
  - `Neo4jVectorStorage` – writes vectors/metadata as Neo4j nodes; uses `NEO4J_*` connection settings.
  - `Neo4jEmbeddingStoreVectorStorage` (alias `Neo4jEmbeddingStore`) – uses LangChain4j’s Neo4jEmbeddingStore with native vector indexes; honors `NEO4J_METADATA_PREFIX`, `NEO4J_AWAIT_INDEX_TIMEOUT`, `NEO4J_EMBEDDING_DIMENSION` plus the standard `NEO4J_*` vars.

## Server configuration and document lifecycle

The server accepts `WORKING_DIR` and `WORKSPACE` for file location and workspace isolation. With an empty workspace it uses the existing storage directory and legacy Neo4j storage identities. An explicit workspace takes precedence over `NEO4J_WORKSPACE`. Workspace names must start with a letter and may contain letters, digits, and interior underscores. Select the four storage families independently.

| Variable | Kotlin implementations |
| --- | --- |
| `LIGHTRAG_KV_STORAGE` | `JsonKVStorage`, `Neo4jKVStorage`, `MongoKVStorage` |
| `LIGHTRAG_DOC_STATUS_STORAGE` | `JsonDocStatusStorage`, `Neo4jDocStatusStorage`, `MongoDocStatusStorage` |
| `LIGHTRAG_GRAPH_STORAGE` | `InMemoryGraphStorage`, `Neo4jGraphStorage`, `MongoGraphStorage` |
| `LIGHTRAG_VECTOR_STORAGE` | `InMemoryVectorStorage`, `Neo4jVectorStorage`, `Neo4jEmbeddingStoreVectorStorage`, `MongoVectorDBStorage` |

Set `MONGO_URI` and `MONGO_DATABASE` for MongoDB. The server keeps the historical default database `lightrag`. Set `MONGO_DATABASE` or `MONGO_DB` explicitly if an existing deployment uses another database name. `MONGODB_WORKSPACE` overrides the MongoDB collection workspace when set. `MONGO_KG_COLLECTION` selects the graph namespace (default `MDB_KG`). Each storage family and workspace now has a distinct collection name.

```dotenv
LIGHTRAG_KV_STORAGE=MongoKVStorage
LIGHTRAG_DOC_STATUS_STORAGE=MongoDocStatusStorage
LIGHTRAG_GRAPH_STORAGE=MongoGraphStorage
LIGHTRAG_VECTOR_STORAGE=MongoVectorDBStorage
```

The vector backend requires MongoDB Vector Search and permission to manage search indexes. It creates a cosine index for each vector collection using the embedding model's dimension. Queries against populated collections require the index to be queryable. Use a fresh workspace or rebuild the vector collections when changing embedding models. Python and Kotlin use different graph layouts and ingestion metadata. Use separate databases or workspaces when running both servers.

#### Migrating legacy Kotlin MongoDB collections

Stop all writers and back up the database. For each legacy collection, verify the workspace and storage family of its rows, then copy the rows into a new collection named `lightrag.v2.<family>.<workspace>.<namespace>`. Encode the workspace and namespace as unpadded base64url UTF-8. Use the effective workspace, including any `MONGODB_WORKSPACE` override. The default workspace encodes to an empty string.

The storage families are `graph`, `kv`, `status`, and `vector`. The graph namespace is set by `MONGO_KG_COLLECTION` and defaults to `MDB_KG`, giving `lightrag.v2.graph..TURCX0tH` in the default workspace. In that same workspace, the KV namespace `full_docs` becomes `lightrag.v2.kv..ZnVsbF9kb2Nz`. Preserve each document's BSON fields and `_id`. Verify row counts before starting the server, which creates the required status and vector indexes. Keep the legacy collections as a backup.

A populated legacy collection with no destination causes startup to fail with both names. If a legacy name was shared by several workspaces or storage families, copy each verified subset to its own destination. If you verify a destination has no legacy rows, create the destination empty. Use a backup or restore the affected workspace from its source documents if ownership cannot be established.



Neo4j stores workspace membership in a dedicated label and keeps entity type as a property. During startup it adds the new label to legacy nodes whose only label is the workspace label, leaving the legacy labels and relationships intact. Stop older graph writers before upgrading. If startup reports ambiguous legacy ownership, verify the affected node’s owner from the original workspace records. Migrate the verified owner first when its labels are unambiguous, or correct the labels from those records before restarting. Workspace full-text indexes are created under new, workspace-specific names.

Run the storage integration tests from the repository root with Docker running:

```bash
./gradlew :kotlin-lightrag:mongoIntegrationTest
./gradlew :kotlin-lightrag:neo4jIntegrationTest
```

Testcontainers starts MongoDB Atlas Local or Neo4j Community Edition on dynamically allocated ports and removes the containers after the tests. The Neo4j suite covers both vector implementations, including the native Neo4j vector index. The suites use deterministic embeddings and require no Atlas account or model credentials. The regular Gradle `test` task runs without Docker.

Set `ENABLE_LLM_CACHE=true` to store query answers with the configured KV backend. The file-backed stores assume a single Kotlin process owns each workspace.

`POST /documents/upload` accepts one multipart `file` up to 20 MiB. The Kotlin parsers read UTF-8 text, PDF text layers, and DOCX paragraphs. Use `?engine=legacy|native|mineru|docling` or a simple filename hint such as `report[docling].pdf`. Set `LIGHTRAG_PARSER_PYTHON` to the executable from a Python LightRAG installation to enable PPTX/XLSX, MinerU, Docling, and the Python native DOCX parser. MinerU and Docling use the Python parser's endpoint settings. The Kotlin index ingests the text from their sidecar blocks.

`POST /documents/reprocess_failed` takes `{"doc_ids":["…"]}` and grants one processing attempt to each selected failed document. Startup marks interrupted processing as failed so it can be retried. Retries reuse any saved extraction contributions, and re-uploading the same content leaves existing status records as they are.

`DELETE /documents/delete_document` removes document chunks, embeddings, and document metadata. It rebuilds shared graph records from the remaining documents' saved extraction contributions. Ingestion commits the document's candidate lists in `full_entities` and `full_relations` before touching the graph. `entity_chunks` and `relation_chunks` retain all source chunks. Graph records keep a bounded projection controlled by `SOURCE_IDS_LIMIT_METHOD` (`KEEP` or `FIFO`) and `MAX_SOURCE_IDS_PER_ENTITY` / `MAX_SOURCE_IDS_PER_RELATION` (200 each by default). A table of saved extraction contributions in `full_docs` supports rebuilding without re-extraction. Rebuilding still requires embeddings and can call the summary model when the configured summary thresholds are reached. As in Python, purge rebuilds relation descriptions and weights from the capped surviving source projection, even under FIFO. The full surviving attribution stays in tracking. Purge commits graph and vector changes before shrinking the tracking rows, then records progress in the manifest before removing the document's anchors or chunks. A retry can therefore retain or replay attribution after a partial write. Legacy documents without a manifest, or documents whose graph records moved outside it, return HTTP 409. Retain the source documents and reindex in a fresh workspace to create manifests for legacy data.

Set `RERANK_BINDING` to `cohere`, `jina`, or `aliyun` to use that provider's request format and defaults, or to `null` to disable reranking. Override the endpoint and model with `RERANK_BINDING_HOST` and `RERANK_MODEL`. Setting only a host selects the Cohere-compatible format. `RERANK_BINDING_API_KEY` overrides the provider key (`COHERE_API_KEY`, `JINA_API_KEY`, or `DASHSCOPE_API_KEY`).

For Cohere-compatible endpoints, `RERANK_ENABLE_CHUNKING=true` splits long candidates into token windows using `RERANK_MAX_TOKENS_PER_DOC` (default 4096). The maximum window score is used for each original candidate. `MIN_RERANK_SCORE` filters results before the final chunk and token limits. The API defaults to 0.0, which disables score filtering. `MAX_ASYNC_RERANK` bounds concurrent calls and `RERANK_TIMEOUT` sets their time budget in seconds. `RERANK_BY_DEFAULT` controls the default request behavior. A request can set `enable_rerank: false` to use the original retrieval order.

### Query input and expansion

RAG queries require a minimum weight of three. Chinese, Japanese, and Korean code points in the supported Unicode blocks count as two, and `bypass` accepts any non-blank prompt. The REST query accepts `hl_keywords` and `ll_keywords` as explicit search terms. If both lists are empty, keyword extraction uses the current question and caches usable results when the LLM cache is enabled.

Ollama chat defaults to `mix`. Prefix a question with a mode such as `/local` or `/bypass`, or use `/localcontext` for context-only retrieval. Brackets supply response instructions, as in `/local[Use bullet points] Which documents describe the update?`.

### JSON repair

`lightrag.utils.JsonRepair.repair(text)` is a Kotlin/JVM JSON recovery function. It handles ordinary JSON values and common malformed input such as unquoted keys, single quotes, missing separators and closing delimiters, comments, and JSON wrapped in model prose or code fences. Keyword and entity/relation extraction use it when direct JSON decoding fails. Repair does not invoke Python. The Python package's schema-guided repair and streaming-specific modes have separate behavior.

### Knowledge graph retrieval

`KG_CHUNK_PICK_METHOD=VECTOR` ranks only chunks referenced by matching entities and relations against the original query. `WEIGHT` uses chunk frequency and the rank of the associated graph record. Vector selection falls back to weighted selection if stored vectors are missing. `RELATED_CHUNK_NUMBER` controls the per-group budget and defaults to 5. Set it to 0 to disable graph-related chunks while retaining direct vector chunks in `mix` mode.

### Query context and citations

Query limits apply to complete ranked chunks. The renderer checks the actual system prompt, question, JSON rows, and citation list against the token budget. Context and prompt previews use the same selection. If stored chunks have parent headings, `ENABLE_CONTENT_HEADINGS` includes their path in the context by default. Set `USER_PROMPT_PREFIX` to prepend instructions, or use `USER_PROMPT_PREFIX_FILE` to load a Markdown or text file from `PROMPT_DIR/user_prompt`. A request can suppress the prefix with `disable_user_prompt_prefix`. Set `include_references` on a JSON query to return the selected citation list.

### Final prompts

The Kotlin query API accepts `conversation_history` entries with `role` and `content`. The model receives the rendered system prompt, the history in its original order, and the current question. History is used for answer generation. Queries carrying history bypass the shared answer cache. `only_need_prompt` displays the system prompt and current question, matching the Python preview. The Kotlin core also accepts an optional `systemPrompt` argument on `query` and `aquery`; the context and response instructions are substituted into that template in RAG modes.

### Knowledge graph generation

A document's extraction records carry chunk IDs and source paths into the graph and vector stores. Set `MAX_GLEANING=0` to disable the follow-up extraction, which otherwise runs once per chunk when the request fits `MAX_EXTRACT_INPUT_TOKENS`. Description merging uses `FORCE_LLM_SUMMARY_ON_MERGE`, `SUMMARY_MAX_TOKENS`, `SUMMARY_CONTEXT_SIZE`, and `SUMMARY_LENGTH_RECOMMENDED`. Set `EMBEDDING_TOKEN_LIMIT` for your embedding model to cap indexed graph text while retaining the complete graph description.

## Using `LightRAG`
```kotlin
val rag = LightRAG(
    workingDir = "./rag_storage",
    chatModel = /* ChatModel instance, e.g., OpenAiChatModel */,
    embeddingModel = /* EmbeddingModel instance */,
    graphStorageName = "InMemoryGraphStorage",      // or "Neo4jGraphStorage"
    vectorStorageName = "InMemoryVectorStorage",    // or "Neo4jVectorStorage"
    addonConfig = AddonConfig(
        neo4j = Neo4jConfig(
            uri = System.getenv("NEO4J_URI") ?: "bolt://localhost:7687",
            username = System.getenv("NEO4J_USERNAME") ?: "neo4j",
            password = System.getenv("NEO4J_PASSWORD") ?: "neo4j",
            database = System.getenv("NEO4J_DATABASE")
        ),
        overrides = LightRagOverrides(
            chunkTokenSize = 256,
            chunkOverlapTokenSize = 16,
            cosineBetterThreshold = 0.2,
            entityTypes = listOf("Person", "Organization", "Location", "Event", "Concept"),
            language = "English"
        )
    )
)

// Insert content (returns trackId)
val trackId = rag.insert("Some document text")

// Query
val result = rag.query(
    "What does the document say?",
    QueryParam(
        mode = "naive",              // naive | local | global | hybrid | mix
        includeReferences = true,
        topK = 3,
        chunkTopK = 3
    )
)
println(result?.content)
```

### Configuring KV storage
- By default, KV/doc-status stores use JSON files under `workingDir` (`JsonKVStorage`/`JsonDocStatusStorage`). The same `workingDir` passed to `LightRAG` is used for these files.
- To persist KV/doc-status in Neo4j (shared caches across runs/nodes), construct the storages and pass them into `LightRAG`:
```kotlin
val embeddingModel = /* EmbeddingModel instance */
val neo4jConfig =
    mapOf(
        "neo4j" to
            mapOf(
                "uri" to (System.getenv("NEO4J_URI") ?: "bolt://localhost:7687"),
                "username" to (System.getenv("NEO4J_USERNAME") ?: "neo4j"),
                "password" to (System.getenv("NEO4J_PASSWORD") ?: "neo4j"),
            ),
    )

val hashingKv = Neo4jKVStorage("hash_cache", "default", neo4jConfig, embeddingModel)
val docStatus = Neo4jDocStatusStorage("doc_status", "default", neo4jConfig, embeddingModel)
val fullDocs = Neo4jKVStorage("full_docs", "default", neo4jConfig, embeddingModel)
// Optional: use Neo4j for chunks/entities/relations too
val textChunks = Neo4jKVStorage("text_chunks", "default", neo4jConfig, embeddingModel)

runBlocking {
    listOf(hashingKv, docStatus, fullDocs, textChunks).forEach { it.initialize() }
}

val rag =
    LightRAG(
        chatModel = /* ChatModel instance */,
        embeddingModel = embeddingModel,
        hashingKv = hashingKv,                        // enables LLM hashing cache
        docStatusStorageOverride = docStatus,
        fullDocsStorageOverride = fullDocs,
        textChunksStorageOverride = textChunks,       // omit to keep JSON-backed chunks
        // fullEntitiesStorageOverride / fullRelationsStorageOverride can also be set
    )
```

## Running Examples
- Neo4j graph + Neo4j vector store:  
  `./gradlew execute -PmainClass=lightrag.examples.LightRagOpenAiNeo4jVectorDemoKt`
- Neo4j graph (vector in-memory):  
  `./gradlew execute -PmainClass=lightrag.examples.LightRagOpenAiNeo4jDemoKt`
- JSON-backed KV/doc status/vector stores (persists under `./json_demo_storage`):  
  `./gradlew execute -PmainClass=lightrag.examples.LightRagJsonStorageDemoKt`
- Neo4j KV/doc status persistence (graph/vector in-memory):  
  `./gradlew execute -PmainClass=lightrag.examples.LightRagNeo4jKVExampleKt`
- Simple insert/query (in-memory):  
  `./gradlew execute -PmainClass=lightrag.examples.InsertExampleKt`

Ensure Neo4j is running and the environment variables above are set for the Neo4j demos.
