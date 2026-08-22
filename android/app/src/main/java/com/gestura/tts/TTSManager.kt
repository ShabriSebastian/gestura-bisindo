package com.gestura.tts

import android.content.Context
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Android TTS backend — replaces the desktop gTTS backend (src/tts_nlp/tts.py).
 * Indonesian voice, fully offline. Lifecycle: construct in onCreate,
 * shutdown() in onDestroy.
 */
class TTSManager(context: Context) {

    private val speaking = AtomicBoolean(false)
    private var ready = false

    private val tts = TextToSpeech(context) { status ->
        if (status == TextToSpeech.SUCCESS) {
            ready = true
        }
    }

    init {
        tts.language = Locale("id", "ID")
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String?) {
                speaking.set(true)
            }

            override fun onDone(utteranceId: String?) {
                speaking.set(false)
            }

            @Deprecated("Deprecated in Java")
            override fun onError(utteranceId: String?) {
                speaking.set(false)
            }
        })
    }

    val isSpeaking: Boolean
        get() = speaking.get()

    fun speak(text: String) {
        if (!ready || text.isBlank() || speaking.get()) return
        speaking.set(true)  // set before queueing so callers can't double-fire
        tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, "gestura-${System.nanoTime()}")
    }

    fun stop() {
        tts.stop()
        speaking.set(false)
    }

    fun shutdown() {
        tts.stop()
        tts.shutdown()
    }
}
