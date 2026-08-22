package com.gestura.ui

import android.content.Intent
import android.os.Bundle
import android.widget.Button
import androidx.appcompat.app.AppCompatActivity
import com.gestura.R
import com.gestura.network.ConnectionHolder

/** Entry point: pick which side of the counter this tablet is on. */
class ModeSelectActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_mode_select)

        // Root of the task — no connection should outlive a return to this screen.
        ConnectionHolder.clear()

        findViewById<Button>(R.id.btnCustomer).setOnClickListener {
            startPairing(PairingActivity.ROLE_CUSTOMER)
        }
        findViewById<Button>(R.id.btnCs).setOnClickListener {
            startPairing(PairingActivity.ROLE_CS)
        }
    }

    private fun startPairing(role: String) {
        startActivity(
            Intent(this, PairingActivity::class.java)
                .putExtra(PairingActivity.EXTRA_ROLE, role)
        )
    }
}
