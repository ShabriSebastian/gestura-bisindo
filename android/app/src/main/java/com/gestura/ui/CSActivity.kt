package com.gestura.ui

import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.gestura.R
import com.gestura.network.ConnectionHolder
import com.gestura.network.GesturaClient
import com.gestura.tts.TTSManager

/**
 * CS officer's screen. Deliberately holds no camera and no inference — it is a
 * display plus a reply box. All heavy lifting happens on the customer tablet.
 */
class CSActivity : AppCompatActivity() {

    private lateinit var tvCustomerBuffer: TextView
    private lateinit var tvUtterance: TextView
    private lateinit var tvStatus: TextView
    private lateinit var etResponse: EditText
    private lateinit var btnSend: Button
    private lateinit var btnReconnect: Button
    private lateinit var cbSpeak: CheckBox

    private lateinit var ttsManager: TTSManager

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_cs)

        tvCustomerBuffer = findViewById(R.id.tvCustomerBuffer)
        tvUtterance = findViewById(R.id.tvUtterance)
        tvStatus = findViewById(R.id.tvStatus)
        etResponse = findViewById(R.id.etResponse)
        btnSend = findViewById(R.id.btnSend)
        btnReconnect = findViewById(R.id.btnReconnect)
        cbSpeak = findViewById(R.id.cbSpeak)

        ttsManager = TTSManager(this)

        btnSend.setOnClickListener { sendResponse() }
        btnReconnect.setOnClickListener { reconnect() }

        renderConnectionState(ConnectionHolder.client?.isConnected == true)
    }

    override fun onStart() {
        super.onStart()
        attach(ConnectionHolder.client)
        // Re-sync: messages may have arrived while this activity was detached.
        renderConnectionState(ConnectionHolder.client?.isConnected == true)
    }

    override fun onStop() {
        super.onStop()
        ConnectionHolder.client?.let {
            it.onConnected = null
            it.onDisconnected = null
            it.onLetterReceived = null
            it.onUtteranceReceived = null
        }
    }

    private fun attach(client: GesturaClient?) {
        client ?: return
        client.onConnected = { renderConnectionState(true) }
        client.onDisconnected = { renderConnectionState(false) }
        client.onLetterReceived = { _, textBuffer ->
            // textBuffer is authoritative — never append the letter locally, or
            // the engine's idle auto-space would desync the two screens.
            tvCustomerBuffer.text = textBuffer
        }
        client.onUtteranceReceived = { text, textBuffer ->
            tvUtterance.text = text
            // A new sentence is starting; the live buffer resets with it.
            tvCustomerBuffer.text = textBuffer
            if (cbSpeak.isChecked) ttsManager.speak(text)
        }
    }

    private fun sendResponse() {
        val text = etResponse.text.toString().trim()
        if (text.isEmpty()) return
        ConnectionHolder.client?.sendResponse(text)
        etResponse.setText("")
    }

    /** connect() is one-shot, so reconnecting builds a fresh client. */
    private fun reconnect() {
        val uri = ConnectionHolder.peerUri ?: return
        val old = ConnectionHolder.client
        ConnectionHolder.client = null
        Thread({ old?.disconnect() }, "gestura-ws-reconnect")
            .apply { isDaemon = true }
            .start()

        tvStatus.setText(R.string.pairing_connecting)
        btnReconnect.visibility = View.GONE
        GesturaClient(uri).also {
            ConnectionHolder.client = it
            attach(it)
            it.connectAsync()
        }
    }

    private fun renderConnectionState(connected: Boolean) {
        tvStatus.setText(
            if (connected) R.string.status_customer_connected
            else R.string.status_customer_waiting
        )
        btnSend.isEnabled = connected
        btnReconnect.visibility = if (connected) View.GONE else View.VISIBLE
    }

    override fun onDestroy() {
        super.onDestroy()
        ttsManager.shutdown()
        if (isFinishing) ConnectionHolder.clear()
    }
}
