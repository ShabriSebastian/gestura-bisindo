package com.gestura.network

import org.json.JSONException
import org.json.JSONObject

/**
 * Wire messages exchanged between the customer tablet (server) and the CS
 * tablet (client). Sealed so `when` blocks are exhaustive — adding a message
 * type becomes a compile error everywhere it must be handled.
 */
sealed interface GesturaMessage

/**
 * Customer -> CS, on every confirmed letter.
 *
 * [letter] is a single confirmed label ("A"), a space (" ") when the engine's
 * idle timer appended one, or "" for a pure state sync. [textBuffer] is always
 * the full buffer and is authoritative — the CS side renders it directly and
 * never appends [letter] itself.
 */
data class LetterMessage(val letter: String, val textBuffer: String) : GesturaMessage

/**
 * Customer -> CS, when the buffer is complete and flushed.
 *
 * [text] is the finished utterance. [textBuffer] is the customer's buffer
 * *after* the flush (i.e. ""), so the CS live-buffer view resets in the same
 * message. Reserved for NLP-corrected text once that is ported to Android.
 */
data class UtteranceMessage(val text: String, val textBuffer: String) : GesturaMessage

/** CS -> Customer: the officer's typed reply. */
data class ResponseMessage(val text: String) : GesturaMessage

/** Customer -> CS, every 5 s. Verifies the application dispatch path is alive. */
data object PingMessage : GesturaMessage

/** CS -> Customer, in reply to [PingMessage]. */
data object PongMessage : GesturaMessage

/** JSON serialization over `org.json` only — no external JSON dependency. */
object GesturaProtocol {

    const val PORT = 8765

    private const val KEY_TYPE = "type"
    private const val KEY_LETTER = "letter"
    private const val KEY_TEXT = "text"
    private const val KEY_BUFFER = "textBuffer"

    private const val TYPE_LETTER = "letter"
    private const val TYPE_UTTERANCE = "utterance"
    private const val TYPE_RESPONSE = "response"
    private const val TYPE_PING = "ping"
    private const val TYPE_PONG = "pong"

    fun serialize(msg: GesturaMessage): String = when (msg) {
        is LetterMessage -> JSONObject()
            .put(KEY_TYPE, TYPE_LETTER)
            .put(KEY_LETTER, msg.letter)
            .put(KEY_BUFFER, msg.textBuffer)
        is UtteranceMessage -> JSONObject()
            .put(KEY_TYPE, TYPE_UTTERANCE)
            .put(KEY_TEXT, msg.text)
            .put(KEY_BUFFER, msg.textBuffer)
        is ResponseMessage -> JSONObject()
            .put(KEY_TYPE, TYPE_RESPONSE)
            .put(KEY_TEXT, msg.text)
        PingMessage -> JSONObject().put(KEY_TYPE, TYPE_PING)
        PongMessage -> JSONObject().put(KEY_TYPE, TYPE_PONG)
    }.toString()

    /**
     * Returns null on malformed JSON or an unknown type — never throws, so a
     * truncated or hostile frame cannot take down the socket thread.
     */
    fun deserialize(raw: String): GesturaMessage? = try {
        val o = JSONObject(raw)
        when (o.optString(KEY_TYPE)) {
            TYPE_LETTER -> LetterMessage(o.optString(KEY_LETTER), o.optString(KEY_BUFFER))
            TYPE_UTTERANCE -> UtteranceMessage(o.optString(KEY_TEXT), o.optString(KEY_BUFFER))
            TYPE_RESPONSE -> ResponseMessage(o.optString(KEY_TEXT))
            TYPE_PING -> PingMessage
            TYPE_PONG -> PongMessage
            else -> null
        }
    } catch (e: JSONException) {
        null
    }
}
