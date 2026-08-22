package com.gestura.network

import android.os.Handler
import android.os.Looper
import android.util.Log
import org.java_websocket.client.WebSocketClient
import org.java_websocket.handshake.ServerHandshake
import java.net.URI
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * WebSocket client for the CS tablet. Mirror of [GesturaServer]: callbacks are
 * rebindable and always fire on the main thread.
 *
 * Reconnecting constructs a fresh instance rather than calling reconnect(),
 * keeping the lifecycle symmetric with the server and avoiding the
 * connect()-called-twice family of IllegalStateException.
 */
class GesturaClient(serverUri: URI) : WebSocketClient(serverUri) {

    companion object {
        private const val TAG = "GesturaClient"
        private const val LOST_TIMEOUT_S = 15
        private const val CONNECT_TIMEOUT_S = 10L
    }

    @Volatile var onConnected: (() -> Unit)? = null
    @Volatile var onDisconnected: ((String) -> Unit)? = null
    @Volatile var onLetterReceived: ((letter: String, textBuffer: String) -> Unit)? = null
    @Volatile var onUtteranceReceived: ((text: String, textBuffer: String) -> Unit)? = null

    val isConnected: Boolean get() = isOpen

    private val main = Handler(Looper.getMainLooper())
    private val sendExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "gestura-ws-send").apply { isDaemon = true }
    }

    init {
        connectionLostTimeout = LOST_TIMEOUT_S
        isTcpNoDelay = true // tiny JSON frames; Nagle would add latency
    }

    /** Non-blocking connect; result arrives via [onConnected] / [onDisconnected]. */
    fun connectAsync() {
        Thread({
            val ok = runCatching {
                connectBlocking(CONNECT_TIMEOUT_S, TimeUnit.SECONDS)
            }.getOrDefault(false)
            if (!ok) post { onDisconnected?.invoke("timeout") }
        }, "gestura-ws-connect").apply { isDaemon = true }.start()
    }

    /** Blocking — call off the UI thread. */
    fun disconnect() {
        onConnected = null
        onDisconnected = null
        onLetterReceived = null
        onUtteranceReceived = null
        runCatching { closeBlocking() }
        runCatching { sendExecutor.shutdownNow() }
    }

    fun sendResponse(text: String) = sendMessage(ResponseMessage(text))

    private fun sendMessage(msg: GesturaMessage) {
        if (sendExecutor.isShutdown) return
        runCatching {
            sendExecutor.execute {
                try {
                    if (isOpen) send(GesturaProtocol.serialize(msg))
                } catch (e: Exception) {
                    Log.w(TAG, "send failed", e)
                }
            }
        }
    }

    override fun onOpen(handshake: ServerHandshake) {
        post { onConnected?.invoke() }
    }

    override fun onClose(code: Int, reason: String?, remote: Boolean) {
        post { onDisconnected?.invoke(reason.orEmpty()) }
    }

    override fun onMessage(message: String) {
        when (val msg = GesturaProtocol.deserialize(message)) {
            PingMessage -> sendMessage(PongMessage)
            PongMessage -> Unit
            is LetterMessage -> post {
                onLetterReceived?.invoke(msg.letter, msg.textBuffer)
            }
            is UtteranceMessage -> post {
                onUtteranceReceived?.invoke(msg.text, msg.textBuffer)
            }
            else -> Unit // responses are outbound-only
        }
    }

    /** onError is always followed by onClose, so only log here to avoid a double transition. */
    override fun onError(ex: Exception) {
        Log.w(TAG, "socket error", ex)
    }

    private fun post(body: () -> Unit) {
        main.post { body() }
    }
}
