package com.gestura.network

import android.os.Handler
import android.os.Looper
import android.util.Log
import org.java_websocket.WebSocket
import org.java_websocket.framing.CloseFrame
import org.java_websocket.handshake.ClientHandshake
import org.java_websocket.server.WebSocketServer
import java.net.InetSocketAddress
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * WebSocket server for the customer tablet. Accepts exactly one peer (the CS
 * tablet); a second connection is rejected.
 *
 * Callbacks are rebindable properties rather than constructor arguments because
 * ownership moves from PairingActivity to CustomerActivity after pairing. They
 * are always invoked on the main thread.
 *
 * Lifecycle: [WebSocketServer.start] is one-shot — a Java thread cannot be
 * restarted. Recovering from a bind failure means constructing a new instance.
 */
class GesturaServer(port: Int = GesturaProtocol.PORT) :
    WebSocketServer(InetSocketAddress(port)) {

    companion object {
        private const val TAG = "GesturaServer"

        /** RFC 6455 ping/pong timeout — this is what actually detects a dead socket. */
        private const val LOST_TIMEOUT_S = 15

        /** Application-level JSON ping interval. */
        private const val PING_INTERVAL_MS = 5_000L

        private const val STOP_TIMEOUT_MS = 1_000
    }

    @Volatile var onClientConnected: (() -> Unit)? = null
    @Volatile var onClientDisconnected: (() -> Unit)? = null
    @Volatile var onResponseReceived: ((String) -> Unit)? = null
    @Volatile var onServerError: ((Throwable) -> Unit)? = null

    @Volatile private var peer: WebSocket? = null
    @Volatile private var running = false

    val isClientConnected: Boolean get() = peer?.isOpen == true

    private val main = Handler(Looper.getMainLooper())
    private val sendExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "gestura-ws-send").apply { isDaemon = true }
    }
    private val pingExecutor = Executors.newSingleThreadScheduledExecutor { r ->
        Thread(r, "gestura-ws-ping").apply { isDaemon = true }
    }

    init {
        // Reduces BindException when port 8765 is still in TIME_WAIT.
        isReuseAddr = true
        // Must be set before start().
        connectionLostTimeout = LOST_TIMEOUT_S
    }

    fun startServer() {
        if (running) return
        running = true
        start()
        pingExecutor.scheduleWithFixedDelay(
            { sendMessage(PingMessage) },
            PING_INTERVAL_MS,
            PING_INTERVAL_MS,
            TimeUnit.MILLISECONDS,
        )
    }

    /** Blocking — call off the UI thread. [ConnectionHolder.clear] handles this. */
    fun stopServer() {
        running = false
        onClientConnected = null
        onClientDisconnected = null
        onResponseReceived = null
        onServerError = null
        runCatching { pingExecutor.shutdownNow() }
        runCatching { stop(STOP_TIMEOUT_MS) }
        runCatching { sendExecutor.shutdownNow() }
    }

    fun sendLetter(letter: String, textBuffer: String) =
        sendMessage(LetterMessage(letter, textBuffer))

    /** [textBuffer] is the post-flush buffer, so the CS live view resets too. */
    fun sendUtterance(text: String, textBuffer: String = "") =
        sendMessage(UtteranceMessage(text, textBuffer))

    /**
     * Hops onto a dedicated thread so a library-side stall or exception can
     * never reach the MediaPipe inference thread that calls this.
     * `WebSocket.send` throws the unchecked WebsocketNotConnectedException.
     */
    private fun sendMessage(msg: GesturaMessage) {
        if (sendExecutor.isShutdown) return
        runCatching {
            sendExecutor.execute {
                val conn = peer ?: return@execute
                try {
                    if (conn.isOpen) conn.send(GesturaProtocol.serialize(msg))
                } catch (e: Exception) {
                    Log.w(TAG, "send failed", e)
                }
            }
        }
    }

    override fun onStart() {
        Log.i(TAG, "listening on ${address.port}")
    }

    override fun onOpen(conn: WebSocket, handshake: ClientHandshake) {
        if (peer?.isOpen == true) {
            conn.close(CloseFrame.TRY_AGAIN_LATER, "busy")
            return
        }
        peer = conn
        post { onClientConnected?.invoke() }
    }

    override fun onClose(conn: WebSocket, code: Int, reason: String?, remote: Boolean) {
        if (conn === peer) {
            peer = null
            post { onClientDisconnected?.invoke() }
        }
    }

    override fun onMessage(conn: WebSocket, message: String) {
        when (val msg = GesturaProtocol.deserialize(message)) {
            PingMessage -> sendMessage(PongMessage)
            PongMessage -> Unit // liveness only
            is ResponseMessage -> post { onResponseReceived?.invoke(msg.text) }
            else -> Unit // letters/utterances are outbound-only
        }
    }

    override fun onError(conn: WebSocket?, ex: Exception) {
        Log.w(TAG, "socket error", ex)
        // conn == null means a server-level failure, e.g. BindException.
        if (conn == null) post { onServerError?.invoke(ex) }
    }

    /** Reads the callback at execution time so a detached activity gets a no-op. */
    private fun post(body: () -> Unit) {
        main.post { body() }
    }
}
