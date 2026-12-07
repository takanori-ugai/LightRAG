package lightrag.kg.mongo

import org.junit.Test
import kotlin.test.assertEquals

class MongoCollectionNameTest {
    @Test
    fun `collection identities distinguish all family workspace and namespace combinations`() {
        val names =
            listOf(
                scopedMongoCollectionName("MDB_KG", "full_docs", "kv"),
                scopedMongoCollectionName("full_docs", "MDB_KG", "graph"),
                scopedMongoCollectionName("a_text", "chunks", "vector"),
                scopedMongoCollectionName("a", "text_chunks", "kv"),
                scopedMongoCollectionName("a", "doc_status", "status"),
                scopedMongoCollectionName("a", "doc_status", "kv"),
            )
        assertEquals(names.size, names.toSet().size)
        assertEquals("lightrag.v2.kv..ZnVsbF9kb2Nz", scopedMongoCollectionName("", "full_docs", "kv"))
    }
}
