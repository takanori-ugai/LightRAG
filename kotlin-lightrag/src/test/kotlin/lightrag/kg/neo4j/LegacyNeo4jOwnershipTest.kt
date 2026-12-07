package lightrag.kg.neo4j

import org.junit.Test
import kotlin.test.assertFailsWith

class LegacyNeo4jOwnershipTest {
    @Test
    fun `a single label can identify both the workspace and type`() {
        requireLegacyNeo4jOwnership("Concept", listOf("Concept"), "same-label")
    }

    @Test
    fun `conflicting legacy markers require explicit ownership resolution`() {
        assertFailsWith<IllegalStateException> {
            requireLegacyNeo4jOwnership("alpha", listOf("alpha", "Concept"), "stale-type")
        }
        assertFailsWith<IllegalStateException> {
            requireLegacyNeo4jOwnership("beta", listOf("beta", "alpha"), "foreign")
        }
    }
}
