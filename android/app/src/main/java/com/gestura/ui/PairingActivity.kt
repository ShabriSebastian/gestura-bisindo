package com.gestura.ui

import android.content.Intent
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.google.zxing.BarcodeFormat
import com.journeyapps.barcodescanner.BarcodeEncoder
import com.journeyapps.barcodescanner.ScanContract
import com.journeyapps.barcodescanner.ScanOptions
import com.gestura.R
import com.gestura.network.ConnectionHolder
import com.gestura.network.GesturaClient
import com.gestura.network.GesturaProtocol
import com.gestura.network.GesturaServer
import com.gestura.utils.NetworkUtils
import java.net.BindException
import java.net.URI

/**
 * Pairs the two tablets over the local network.
 *
 * Customer: resolves its own IP, starts the server, shows a QR of the ws:// URL
 * and waits for the CS tablet. CS: scans that QR (or takes a typed IP) and
 * connects. Either way the live connection is parked in [ConnectionHolder] and
 * the role's main activity takes it from there.
 */
class PairingActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_ROLE = "role"
        const val ROLE_CUSTOMER = "customer"
        const val ROLE_CS = "cs"

        private const val QR_SIZE_PX = 600
    }

    private lateinit var role: String
    private lateinit var tvTitle: TextView
    private lateinit var tvStatus: TextView
    private lateinit var btnRetry: Button
    private lateinit var groupCustomer: View
    private lateinit var groupCs: View
    private lateinit var ivQrCode: ImageView
    private lateinit var tvWsUrl: TextView
    private lateinit var btnScan: Button
    private lateinit var btnConnect: Button
    private lateinit var etManualIp: EditText

    /** Set once the connection is handed to the next activity, so teardown is skipped. */
    private var handedOff = false

    private val scanLauncher = registerForActivityResult(ScanContract()) { result ->
        val contents = result.contents ?: return@registerForActivityResult
        val uri = NetworkUtils.parseWsUrl(contents)
        if (uri == null) {
            showStatus(getString(R.string.pairing_error_bad_qr))
        } else {
            connectAsClient(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_pairing)

        role = intent.getStringExtra(EXTRA_ROLE) ?: ROLE_CUSTOMER
        tvTitle = findViewById(R.id.tvPairingTitle)
        tvStatus = findViewById(R.id.tvPairingStatus)
        btnRetry = findViewById(R.id.btnPairingRetry)
        groupCustomer = findViewById(R.id.groupCustomer)
        groupCs = findViewById(R.id.groupCs)
        ivQrCode = findViewById(R.id.ivQrCode)
        tvWsUrl = findViewById(R.id.tvWsUrl)
        btnScan = findViewById(R.id.btnScan)
        btnConnect = findViewById(R.id.btnConnect)
        etManualIp = findViewById(R.id.etManualIp)

        if (role == ROLE_CUSTOMER) startCustomerPairing() else startCsPairing()
    }

    // --- customer side -------------------------------------------------------

    private fun startCustomerPairing() {
        tvTitle.setText(R.string.pairing_customer_title)
        groupCustomer.visibility = View.VISIBLE
        groupCs.visibility = View.GONE
        btnRetry.setOnClickListener { retryServer() }
        startServer()
    }

    private fun startServer() {
        val ip = NetworkUtils.getLocalIpAddress()
        if (ip == null) {
            showError(getString(R.string.pairing_error_no_wifi))
            return
        }

        val url = NetworkUtils.buildWsUrl(ip)
        tvWsUrl.text = url
        ivQrCode.setImageBitmap(
            BarcodeEncoder().encodeBitmap(url, BarcodeFormat.QR_CODE, QR_SIZE_PX, QR_SIZE_PX)
        )

        val server = GesturaServer().apply {
            onClientConnected = { handOff(Intent(this@PairingActivity, CustomerActivity::class.java)) }
            onServerError = { t -> onServerFailed(t) }
        }
        ConnectionHolder.server = server
        server.startServer()
        showStatus(getString(R.string.pairing_waiting))
    }

    private fun onServerFailed(t: Throwable) {
        val msg = if (t is BindException) {
            getString(R.string.pairing_error_port_busy, GesturaProtocol.PORT)
        } else {
            getString(R.string.pairing_error_connect, t.message.orEmpty())
        }
        showError(msg)
    }

    /** start() is one-shot, so recovery always builds a fresh server instance. */
    private fun retryServer() {
        ConnectionHolder.clear()
        btnRetry.visibility = View.GONE
        if (role == ROLE_CUSTOMER) startServer() else showStatus(getString(R.string.pairing_connecting))
    }

    // --- CS side -------------------------------------------------------------

    private fun startCsPairing() {
        tvTitle.setText(R.string.pairing_cs_title)
        groupCustomer.visibility = View.GONE
        groupCs.visibility = View.VISIBLE
        tvStatus.text = ""

        btnScan.setOnClickListener {
            scanLauncher.launch(
                ScanOptions()
                    .setDesiredBarcodeFormats(ScanOptions.QR_CODE)
                    .setPrompt(getString(R.string.pairing_scan_prompt))
                    .setBeepEnabled(false)
                    .setOrientationLocked(true)
            )
        }
        btnConnect.setOnClickListener {
            val uri = NetworkUtils.parseWsUrl(etManualIp.text.toString())
            if (uri == null) {
                showStatus(getString(R.string.pairing_error_bad_qr))
            } else {
                connectAsClient(uri)
            }
        }
        btnRetry.setOnClickListener {
            btnRetry.visibility = View.GONE
            setCsInputsEnabled(true)
        }
    }

    private fun connectAsClient(uri: URI) {
        setCsInputsEnabled(false)
        showStatus(getString(R.string.pairing_connecting))

        val client = GesturaClient(uri).apply {
            onConnected = { handOff(Intent(this@PairingActivity, CSActivity::class.java)) }
            onDisconnected = { reason ->
                showError(getString(R.string.pairing_error_connect, reason))
                setCsInputsEnabled(true)
            }
        }
        ConnectionHolder.client = client
        ConnectionHolder.peerUri = uri
        client.connectAsync()
    }

    private fun setCsInputsEnabled(enabled: Boolean) {
        btnScan.isEnabled = enabled
        btnConnect.isEnabled = enabled
        etManualIp.isEnabled = enabled
    }

    // --- shared --------------------------------------------------------------

    private fun handOff(intent: Intent) {
        if (handedOff) return
        handedOff = true
        startActivity(intent)
        finish()
    }

    private fun showStatus(msg: String) {
        tvStatus.text = msg
    }

    private fun showError(msg: String) {
        tvStatus.text = msg
        btnRetry.visibility = View.VISIBLE
    }

    override fun onDestroy() {
        super.onDestroy()
        // Only tear down on a real exit — never on a config change or a handoff.
        if (isFinishing && !handedOff) ConnectionHolder.clear()
    }
}
