package com.gestura.network

import java.net.URI

/**
 * Process-scoped holder for the live connection.
 *
 * PairingActivity establishes the socket and the next activity picks it up; a
 * live WebSocket cannot travel in an Intent. Cleared explicitly rather than
 * tied to any activity's lifecycle, so a config change never drops a session.
 */
object ConnectionHolder {

    @Volatile var server: GesturaServer? = null

    @Volatile var client: GesturaClient? = null

    /** Remembered so the CS side can reconnect without re-scanning the QR. */
    @Volatile var peerUri: URI? = null

    /**
     * Safe to call from the UI thread: references are dropped synchronously so
     * no further callback can reach a dying activity, while the blocking
     * shutdown runs on a throwaway daemon thread.
     */
    fun clear() {
        val s = server
        val c = client
        server = null
        client = null
        peerUri = null
        if (s == null && c == null) return
        Thread({
            runCatching { s?.stopServer() }
            runCatching { c?.disconnect() }
        }, "gestura-net-teardown").apply { isDaemon = true }.start()
    }
}
