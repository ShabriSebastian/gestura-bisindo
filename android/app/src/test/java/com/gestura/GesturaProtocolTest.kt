package com.gestura

import com.gestura.network.GesturaProtocol
import com.gestura.network.LetterMessage
import com.gestura.network.PingMessage
import com.gestura.network.PongMessage
import com.gestura.network.ResponseMessage
import com.gestura.network.UtteranceMessage
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/**
 * Pure-JVM checks on the wire format. Runs without a device, alongside
 * FeatureExtractorTest.
 */
class GesturaProtocolTest {

    @Test
    fun `round trips every message type`() {
        val messages = listOf(
            LetterMessage("A", "BELI PULSA"),
            UtteranceMessage("BELI PULSA", ""),
            ResponseMessage("Baik, silakan tunggu."),
            PingMessage,
            PongMessage,
        )
        for (msg in messages) {
            assertEquals(msg, GesturaProtocol.deserialize(GesturaProtocol.serialize(msg)))
        }
    }

    @Test
    fun `round trips the space and empty letter forms`() {
        // " " carries the engine's idle auto-space; "" is a pure buffer sync.
        for (letter in listOf(" ", "")) {
            val msg = LetterMessage(letter, "BELI ")
            assertEquals(msg, GesturaProtocol.deserialize(GesturaProtocol.serialize(msg)))
        }
    }

    @Test
    fun `emits the documented wire schema`() {
        val o = JSONObject(GesturaProtocol.serialize(LetterMessage("J", "HALO")))
        assertEquals("letter", o.getString("type"))
        assertEquals("J", o.getString("letter"))
        assertEquals("HALO", o.getString("textBuffer"))
    }

    @Test
    fun `returns null instead of throwing on bad input`() {
        assertNull(GesturaProtocol.deserialize("{bad json"))
        assertNull(GesturaProtocol.deserialize(""))
        assertNull(GesturaProtocol.deserialize("[]"))
        assertNull(GesturaProtocol.deserialize("""{"type":"nope"}"""))
        assertNull(GesturaProtocol.deserialize("""{"noType":1}"""))
    }

    @Test
    fun `tolerates missing fields`() {
        assertEquals(
            LetterMessage("", ""),
            GesturaProtocol.deserialize("""{"type":"letter"}"""),
        )
    }
}
