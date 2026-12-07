package lightrag.di

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.Encoding
import com.knuddels.jtokkit.api.EncodingRegistry
import com.knuddels.jtokkit.api.EncodingType
import com.typesafe.config.Config
import com.typesafe.config.ConfigFactory
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.StreamingChatModel
import dev.langchain4j.model.embedding.EmbeddingModel
import lightrag.core.AddonConfig
import lightrag.core.LightRAG
import lightrag.core.LightRagOverrides
import lightrag.core.Neo4jConfig
import lightrag.llm.DualChatModel
import lightrag.llm.LLMFactory
import lightrag.operate.configuredReranker
import lightrag.operate.loadUserPromptPrefix
import lightrag.services.IngestionService
import lightrag.services.QueryService
import lightrag.services.StorageManager
import org.koin.core.qualifier.named
import org.koin.dsl.module

val appModule =
    module {
        single {
            val rawConfig: Config = ConfigFactory.load()
            val lightragConfig = rawConfig.getConfig("lightrag")
            val openaiConfig = lightragConfig.getConfig("openai")
            val ollamaConfig = lightragConfig.getConfig("ollama")
            val neo4jConfig = lightragConfig.getConfig("neo4j")
            val mongodbConfig = lightragConfig.getConfig("mongodb")
            val storageConfig = lightragConfig.getConfig("storage")
            val addonConfigValues = lightragConfig.getConfig("addon_config")

            LightRagConfig(
                openai =
                    OpenAiConfig(
                        apiKey = System.getenv("OPENAI_API_KEY") ?: openaiConfig.getString("api_key"),
                        chatModelName = openaiConfig.getString("chat_model_name"),
                        embeddingModelName = openaiConfig.getString("embedding_model_name"),
                        embeddingModelDimensions = openaiConfig.getInt("embedding_model_dimensions"),
                    ),
                ollama =
                    OllamaConfig(
                        baseUrl = System.getenv("OLLAMA_BASE_URL") ?: ollamaConfig.getString("base_url"),
                        chatModelName = ollamaConfig.getString("chat_model_name"),
                        embeddingModelName = ollamaConfig.getString("embedding_model_name"),
                    ),
                neo4j =
                    Neo4jConfig(
                        uri = System.getenv("NEO4J_URI") ?: neo4jConfig.getString("uri"),
                        username = System.getenv("NEO4J_USERNAME") ?: neo4jConfig.getString("username"),
                        password = System.getenv("NEO4J_PASSWORD") ?: neo4jConfig.getString("password"),
                    ),
                mongodb =
                    MongoDbConfig(
                        uri = System.getenv("MONGO_URI") ?: mongodbConfig.getString("uri"),
                        database = System.getenv("MONGO_DATABASE") ?: System.getenv("MONGO_DB") ?: mongodbConfig.getString("database"),
                    ),
                storage =
                    StorageConfig(
                        workingDir = System.getenv("WORKING_DIR") ?: storageConfig.getString("working_dir"),
                        graphStorageName = System.getenv("LIGHTRAG_GRAPH_STORAGE") ?: storageConfig.getString("graph_storage_name"),
                        vectorStorageName = System.getenv("LIGHTRAG_VECTOR_STORAGE") ?: storageConfig.getString("vector_storage_name"),
                        workspace = System.getenv("WORKSPACE") ?: "",
                        kvStorageName = System.getenv("LIGHTRAG_KV_STORAGE") ?: "JsonKVStorage",
                        docStatusStorageName = System.getenv("LIGHTRAG_DOC_STATUS_STORAGE") ?: "JsonDocStatusStorage",
                        enableLlmCache = System.getenv("ENABLE_LLM_CACHE")?.toBoolean() ?: false,
                    ),
                addonConfig =
                    AddonConfigConfig(
                        chunkTokenSize = addonConfigValues.getInt("chunk_token_size"),
                        chunkOverlapTokenSize = addonConfigValues.getInt("chunk_overlap_token_size"),
                        cosineBetterThreshold = addonConfigValues.getDouble("cosine_better_threshold"),
                        entityTypes = addonConfigValues.getStringList("entity_types"),
                        language = addonConfigValues.getString("language"),
                    ),
                resetStorage =
                    System.getenv("LIGHTRAG_RESET_STORAGE")?.toBoolean()
                        ?: lightragConfig.getBoolean("reset_storage"),
            )
        }

        single {
            val lightRagConfig = get<LightRagConfig>()
            val chatModel =
                LLMFactory.createChatModel(
                    binding = "openai",
                    modelName = lightRagConfig.openai.chatModelName,
                    apiKey = lightRagConfig.openai.apiKey,
                )
            DualChatModel(chatModel)
        }

        single<ChatModel> { get<DualChatModel>() }

        single<StreamingChatModel> {
            val lightRagConfig = get<LightRagConfig>()
            LLMFactory.createStreamingChatModel(
                binding = "openai",
                modelName = lightRagConfig.openai.chatModelName,
                apiKey = lightRagConfig.openai.apiKey,
            )
        }

        single<EmbeddingModel> {
            val lightRagConfig = get<LightRagConfig>()
            LLMFactory.createEmbeddingModel(
                binding = "openai",
                modelName = lightRagConfig.openai.embeddingModelName,
                apiKey = lightRagConfig.openai.apiKey,
            )
        }

        single {
            val lightRagConfig = get<LightRagConfig>()
            AppConfig(
                chatModel = get(),
                embeddingModel = get(),
                workingDir = lightRagConfig.storage.workingDir,
                graphStorageName = lightRagConfig.storage.graphStorageName,
                vectorStorageName = lightRagConfig.storage.vectorStorageName,
                workspace = lightRagConfig.storage.workspace,
                kvStorageName = lightRagConfig.storage.kvStorageName,
                docStatusStorageName = lightRagConfig.storage.docStatusStorageName,
                enableLlmCache = lightRagConfig.storage.enableLlmCache,
                addonConfig =
                    AddonConfig(
                        neo4j = lightRagConfig.neo4j,
                        overrides =
                            LightRagOverrides(
                                chunkTokenSize = lightRagConfig.addonConfig.chunkTokenSize,
                                chunkOverlapTokenSize = lightRagConfig.addonConfig.chunkOverlapTokenSize,
                                entityTypes = lightRagConfig.addonConfig.entityTypes,
                                language = lightRagConfig.addonConfig.language,
                                cosineBetterThreshold = lightRagConfig.addonConfig.cosineBetterThreshold,
                            ),
                        cosineBetterThreshold = lightRagConfig.addonConfig.cosineBetterThreshold,
                    ),
            )
        }

        single { Encodings.newDefaultEncodingRegistry() }
        single { get<EncodingRegistry>().getEncoding(EncodingType.CL100K_BASE) }

        single(named("tokenizer")) {
            val enc = get<Encoding>()
            val tokenizer: (String) -> List<Int> = { text: String ->
                val intArrayList = enc.encode(text)
                val list = mutableListOf<Int>()
                for (i in 0 until intArrayList.size()) {
                    list.add(intArrayList.get(i))
                }
                list
            }
            tokenizer
        }

        single(named("decoder")) {
            val enc = get<Encoding>()
            val decoder: (List<Int>) -> String = { list ->
                val intArrayList =
                    com.knuddels.jtokkit.api
                        .IntArrayList()
                list.forEach { intArrayList.add(it) }
                enc.decode(intArrayList)
            }
            decoder
        }

        single(named("globalConfig")) {
            val appConfig = get<AppConfig>()
            val overrides = appConfig.addonConfig.overrides
            val chunkTokenSize = overrides.chunkTokenSize ?: 1200
            val chunkOverlapTokenSize = overrides.chunkOverlapTokenSize ?: 100
            val entityTypes = overrides.entityTypes ?: listOf("Person", "Organization", "Location", "Event", "Concept")
            val language = overrides.language ?: "English"
            val reranker = configuredReranker(System.getenv())
            mapOf(
                "rerank_model_func" to reranker,
                "enable_content_headings" to (System.getenv("ENABLE_CONTENT_HEADINGS")?.toBoolean() ?: true),
                "user_prompt_prefix" to loadUserPromptPrefix(System.getenv()),
                "min_rerank_score" to (System.getenv("MIN_RERANK_SCORE")?.toDouble() ?: 0.0),
                "llm_model_func" to appConfig.chatModel,
                "embedding_func" to appConfig.embeddingModel,
                "neo4j" to get<LightRagConfig>().neo4j,
                "mongo_uri" to get<LightRagConfig>().mongodb.uri,
                "mongo_database" to get<LightRagConfig>().mongodb.database,
                "chunk_token_size" to chunkTokenSize,
                "chunk_overlap_token_size" to chunkOverlapTokenSize,
                "entity_types" to entityTypes,
                "kg_chunk_pick_method" to (System.getenv("KG_CHUNK_PICK_METHOD") ?: "VECTOR"),
                "related_chunk_number" to (System.getenv("RELATED_CHUNK_NUMBER")?.toInt() ?: 5),
                "entity_extract_max_gleaning" to (System.getenv("MAX_GLEANING")?.toInt() ?: 1),
                "max_extract_input_tokens" to (System.getenv("MAX_EXTRACT_INPUT_TOKENS")?.toInt() ?: 20480),
                "force_llm_summary_on_merge" to (System.getenv("FORCE_LLM_SUMMARY_ON_MERGE")?.toInt() ?: 8),
                "summary_max_tokens" to (System.getenv("SUMMARY_MAX_TOKENS")?.toInt() ?: 1200),
                "summary_length_recommended" to (System.getenv("SUMMARY_LENGTH_RECOMMENDED")?.toInt() ?: 600),
                "summary_context_size" to (System.getenv("SUMMARY_CONTEXT_SIZE")?.toInt() ?: 12000),
                "source_ids_limit_method" to System.getenv("SOURCE_IDS_LIMIT_METHOD"),
                "max_source_ids_per_entity" to System.getenv("MAX_SOURCE_IDS_PER_ENTITY")?.toIntOrNull(),
                "max_source_ids_per_relation" to System.getenv("MAX_SOURCE_IDS_PER_RELATION")?.toIntOrNull(),
                "max_file_paths" to System.getenv("MAX_FILE_PATHS")?.toIntOrNull(),
                "file_path_more_placeholder" to System.getenv("FILE_PATH_MORE_PLACEHOLDER"),
                "embedding_token_limit" to System.getenv("EMBEDDING_TOKEN_LIMIT")?.toIntOrNull(),
                "language" to language,
                "keyword_model_id" to "openai:${get<LightRagConfig>().openai.chatModelName}",
                "working_dir" to appConfig.workingDir,
                "enable_llm_cache" to (appConfig.enableLlmCache || appConfig.hashingKv != null),
            ) + appConfig.addonConfig.toMap()
        }

        single {
            val appConfig = get<AppConfig>()
            StorageManager(
                workingDir = appConfig.workingDir,
                embeddingModel = appConfig.embeddingModel,
                graphStorageName = appConfig.graphStorageName,
                vectorStorageName = appConfig.vectorStorageName,
                addonConfig = appConfig.addonConfig,
                globalConfig = get(named("globalConfig")),
                docStatusStorageOverride = appConfig.docStatusStorageOverride,
                fullDocsStorageOverride = appConfig.fullDocsStorageOverride,
                textChunksStorageOverride = appConfig.textChunksStorageOverride,
                fullEntitiesStorageOverride = appConfig.fullEntitiesStorageOverride,
                fullRelationsStorageOverride = appConfig.fullRelationsStorageOverride,
                workspace = appConfig.workspace,
                kvStorageName = appConfig.kvStorageName,
                docStatusStorageName = appConfig.docStatusStorageName,
                enableLlmCache = appConfig.enableLlmCache,
                cacheOverride = appConfig.hashingKv,
            )
        }

        single {
            IngestionService(
                storageManager = get(),
                globalConfig = get(named("globalConfig")),
                tokenizer = get(named("tokenizer")),
                decoder = get(named("decoder")),
            )
        }

        single {
            val storageManager = get<StorageManager>()
            QueryService(
                storageManager = get(),
                chatModel = get(),
                hashingKv = storageManager.llmCache,
                streamingChatModel = get<StreamingChatModel>(),
                globalConfig = get(named("globalConfig")),
                tokenizer = get(named("tokenizer")),
                decoder = get(named("decoder")),
            )
        }

        single {
            LightRAG(
                ingestionService = get(),
                queryService = get(),
                storageManager = get(),
            )
        }
    }
