package lightrag.utils

import kotlinx.serialization.json.Json
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class JsonRepairTest {
    @Test
    fun `recognizes a comment after a closing quote`() {
        val result = repairModelJson("{description:'Makes tools' /* note */}")
        assertEquals(
            "Makes tools",
            (result as kotlinx.serialization.json.JsonObject)["description"]
                ?.let { (it as kotlinx.serialization.json.JsonPrimitive).content },
        )
    }

    @Test
    fun `matches Python json repair default loads on representative recovery cases`() {
        // Expected values were checked against the json-repair version in uv.lock.
        val cases =
            listOf(
                """{name:'東京', active:true tags:[1 2,3""" to """{"name":"東京","active":true,"tags":[1,2,3]}""",
                """[{'a':1}, {unquoted: 'two'},]""" to """[{"a":1},{"unquoted":"two"}]""",
                """{"a":"unclosed""" to """{"a":"unclosed"}""",
                """{"a":"alpha}""" to """{"a":"alpha"}""",
                """["alpha", "beta]""" to """["alpha","beta"]""",
                """{"a": [1,2}""" to """{"a":[1,2]}""",
                """{"a":"unterminated, "b":2}""" to """{"a":"unterminated","b":2}""",
                """{a:"He said "hello" today", b:2}""" to """{"a":"He said \"hello\" today","b":2}""",
                """{a:'It's ok', b:2}""" to """{"a":"It's ok","b":2}""",
                """{a: True, b: None, c: FALSE}""" to """{"a":true,"b":"None","c":false}""",
                """{a:, b:2}""" to """{"a":"","b":2}""",
                """{“key”: “value”}""" to """{"key":"value"}""",
                """[... , 1,,2]""" to """[1,2]""",
                """{1,2}""" to """[1,2]""",
                """["a":1,"b":2]""" to """[{"a":1,"b":2}]""",
                """[{a:1} {a:2}]""" to """[{"a":1},{"a":2}]""",
                """foo {"x":1} then {"y":2}""" to """[{"x":1},{"y":2}]""",
                """{"a":1}{"a":2}""" to """{"a":2}""",
                """[1,2] [3,4]""" to """[3,4]""",
                """({a:1})""" to """{"a":1}""",
                "(1,2)" to "[1,2]",
                "(1,)" to "[1]",
                "(false)" to "false",
                "noise" to "\"\"",
                "null" to "null",
                "42" to "42",
                "/* comment */ {a:1 // comment\n b:2}" to """{"a":1,"b":2}""",
            )
        for ((input, expected) in cases) {
            assertEquals(Json.parseToJsonElement(expected), JsonRepair.repair(input), input)
        }
    }

    @Test
    fun `strict input preserves escapes and nested JSON types`() {
        val source = """{"escape":"\\\n\t\u263a","nested":[false,null,-0.2e1,{"brace":"}"}]}"""
        assertEquals(Json.parseToJsonElement(source), JsonRepair.repair(source))
    }

    @Test
    fun `bounds deeply nested malformed input`() {
        assertFailsWith<IllegalArgumentException> { JsonRepair.repair("[".repeat(500)) }
    }
}
