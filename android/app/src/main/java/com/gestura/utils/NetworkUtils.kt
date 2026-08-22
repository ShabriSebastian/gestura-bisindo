package com.gestura.utils

import com.gestura.network.GesturaProtocol
import java.net.Inet4Address
import java.net.NetworkInterface
import java.net.SocketException
import java.net.URI
import java.net.URISyntaxException

/** Local address discovery for pairing. Requires no runtime permission. */
object NetworkUtils {

    private const val SCHEME = "ws"

    /**
     * Interface-name prefixes in preference order. Ordering matters: cellular
     * (`rmnet*`) interfaces frequently carry a site-local 10.x address, so a
     * naive "first site-local" pick can encode an unreachable IP into the QR.
     */
    private val PREFERRED = listOf("wlan", "ap", "swlan", "eth")

    /**
     * Site-local IPv4 of this device, preferring WiFi/hotspot over cellular.
     * A tablet acting as its own hotspot lands on ap0/swlan0 at 192.168.43.1.
     * Returns null when offline.
     */
    fun getLocalIpAddress(): String? = try {
        NetworkInterface.getNetworkInterfaces()
            .toList()
            .filter { it.isUp && !it.isLoopback }
            .sortedBy { nif -> rank(nif.name) }
            .flatMap { it.inetAddresses.toList() }
            .filterIsInstance<Inet4Address>()
            .firstOrNull { !it.isLoopbackAddress && it.isSiteLocalAddress }
            ?.hostAddress
    } catch (e: SocketException) {
        null
    }

    private fun rank(name: String): Int =
        PREFERRED.indexOfFirst { name.startsWith(it) }.let {
            if (it < 0) PREFERRED.size else it
        }

    fun buildWsUrl(ip: String, port: Int = GesturaProtocol.PORT): String =
        "$SCHEME://$ip:$port"

    /**
     * Parses a scanned QR payload or a manually typed address. Accepts a full
     * `ws://host:port` URL, or a bare IP which is expanded to the default port.
     * Returns null if neither form is valid.
     */
    fun parseWsUrl(raw: String): URI? {
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return null
        asUri(trimmed)?.let { return it }
        return asUri(buildWsUrl(trimmed))
    }

    private fun asUri(raw: String): URI? = try {
        val u = URI(raw)
        if (u.scheme == SCHEME && !u.host.isNullOrBlank() && u.port > 0) u else null
    } catch (e: URISyntaxException) {
        null
    }
}
