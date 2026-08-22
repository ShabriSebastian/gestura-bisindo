package com.gestura.ui

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import com.gestura.R
import com.gestura.inference.EngineOutput
import com.gestura.inference.FeatureExtractor
import com.gestura.inference.GesturaConfig
import com.gestura.inference.GesturaEngine
import com.gestura.inference.TFLiteModel
import com.gestura.network.ConnectionHolder
import com.gestura.network.GesturaServer
import org.json.JSONException
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.Executors

/**
 * Customer-facing screen: camera, MediaPipe, and the classifiers, plus the
 * WebSocket server that streams results to the CS tablet.
 *
 * Deliberately has no TTS — the signer cannot hear it. Where the Phase 5
 * MainActivity spoke the finished buffer, this sends it over the wire.
 */
class CustomerActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "CustomerActivity"
        private const val CAMERA_PERMISSION_CODE = 10
        private const val ASSET_DIR = "gestura"
        private const val HAND_LANDMARKER_ASSET = "hand_landmarker.task"

        /** Same timing as demo.py's update_tts(); network send replaces speech. */
        private const val UTTERANCE_DELAY_MS = 3000L
        private const val MIN_UTTERANCE_CHARS = 2

        private const val RESPONSE_VISIBLE_MS = 30_000L
    }

    private lateinit var previewView: PreviewView
    private lateinit var tvPrediction: TextView
    private lateinit var tvMode: TextView
    private lateinit var tvConfidence: TextView
    private lateinit var tvTextBuffer: TextView
    private lateinit var tvStatus: TextView
    private lateinit var tvResponse: TextView
    private lateinit var tvFatal: TextView

    /** Null when assets/gestura/ is missing — the network layer still runs. */
    private var engine: GesturaEngine? = null
    private var handLandmarker: HandLandmarker? = null
    private val analysisExecutor = Executors.newSingleThreadExecutor()

    /**
     * GesturaEngine is documented single-writer. Button taps arrive on the UI
     * thread, so they queue here and are applied on the MediaPipe thread rather
     * than mutating the engine concurrently.
     */
    private val pendingCommands = ConcurrentLinkedQueue<(GesturaEngine) -> Unit>()

    private val mainHandler = Handler(Looper.getMainLooper())
    private val hideResponse = Runnable { tvResponse.visibility = View.GONE }

    private var lastLetterTime = Long.MIN_VALUE
    private var lastSentBuffer = ""

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_customer)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        previewView = findViewById(R.id.previewView)
        tvPrediction = findViewById(R.id.tvPrediction)
        tvMode = findViewById(R.id.tvMode)
        tvConfidence = findViewById(R.id.tvConfidence)
        tvTextBuffer = findViewById(R.id.tvTextBuffer)
        tvStatus = findViewById(R.id.tvStatus)
        tvResponse = findViewById(R.id.tvResponse)
        tvFatal = findViewById(R.id.tvFatal)

        findViewById<Button>(R.id.btnClear).setOnClickListener {
            pendingCommands.add { it.clearText() }
        }
        findViewById<Button>(R.id.btnBackspace).setOnClickListener {
            pendingCommands.add { it.backspace() }
        }

        engine = buildEngine()
        if (engine == null) {
            // Degraded: no inference, but keep the server up so pairing and the
            // CS screen remain demoable before models are exported.
            tvFatal.visibility = View.VISIBLE
            return
        }

        setupHandLandmarker()
        if (hasCameraPermission()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(
                this, arrayOf(Manifest.permission.CAMERA), CAMERA_PERMISSION_CODE
            )
        }
    }

    override fun onStart() {
        super.onStart()
        attachServer(ConnectionHolder.server)
        renderConnectionState(ConnectionHolder.server?.isClientConnected == true)
    }

    override fun onStop() {
        super.onStop()
        ConnectionHolder.server?.let {
            it.onClientConnected = null
            it.onClientDisconnected = null
            it.onResponseReceived = null
        }
    }

    private fun attachServer(server: GesturaServer?) {
        server ?: return
        server.onClientConnected = {
            renderConnectionState(true)
            // Snapshot so a late-joining CS tablet is not blank.
            server.sendLetter("", engine?.textBuffer ?: "")
        }
        server.onClientDisconnected = { renderConnectionState(false) }
        server.onResponseReceived = { text -> showResponse(text) }
    }

    // --- model loading -------------------------------------------------------

    private fun buildEngine(): GesturaEngine? = try {
        val config = GesturaConfig.fromJson(readAsset("$ASSET_DIR/feature_config.json"))
        GesturaEngine(
            config = config,
            staticModel = TFLiteModel(
                this,
                "${config.defaultStaticModel}_static.tflite",
                readLabels("$ASSET_DIR/label_encoder_static.json"),
            ),
            dynamicModel = TFLiteModel(
                this,
                "${config.defaultDynamicModel}_dynamic.tflite",
                readLabels("$ASSET_DIR/label_encoder_dynamic.json"),
            ),
        )
    } catch (e: IOException) {
        Log.e(TAG, "model assets missing — run export.py + copy_assets.py", e)
        null
    } catch (e: JSONException) {
        Log.e(TAG, "feature_config.json malformed", e)
        null
    } catch (e: RuntimeException) {
        Log.e(TAG, "TFLite init failed", e)
        null
    }

    // --- camera + MediaPipe (salvaged from Phase 5 MainActivity) -------------

    private fun setupHandLandmarker() {
        val options = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(
                BaseOptions.builder().setModelAssetPath(HAND_LANDMARKER_ASSET).build()
            )
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumHands(2)
            .setMinHandDetectionConfidence(0.7f)
            .setMinTrackingConfidence(0.6f)
            .setResultListener { result, _ -> onHandsDetected(result) }
            .build()
        handLandmarker = HandLandmarker.createFromOptions(this, options)
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
            analysis.setAnalyzer(analysisExecutor) { imageProxy ->
                val bitmap = imageProxy.toBitmap()
                imageProxy.close()
                handLandmarker?.detectAsync(
                    BitmapImageBuilder(bitmap).build(),
                    SystemClock.elapsedRealtime(),
                )
            }
            provider.unbindAll()
            provider.bindToLifecycle(
                this, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis
            )
        }, ContextCompat.getMainExecutor(this))
    }

    /** Adapter: MediaPipe world landmarks -> normalized 2x63 engine input. */
    private fun onHandsDetected(result: HandLandmarkerResult) {
        val engine = this.engine ?: return
        val nowMs = SystemClock.elapsedRealtime()

        // Apply queued UI commands here so the engine has exactly one writer.
        while (true) {
            val cmd = pendingCommands.poll() ?: break
            cmd.invoke(engine)
        }

        val worldHands = result.worldLandmarks()
        val hands: Array<FloatArray>? = if (worldHands.isEmpty()) {
            null
        } else {
            val slots = Array(2) { FloatArray(FeatureExtractor.HAND_DIM) }
            val used = booleanArrayOf(false, false)
            for ((handIdx, landmarks) in worldHands.withIndex()) {
                val raw = FloatArray(FeatureExtractor.HAND_DIM)
                for ((i, lm) in landmarks.withIndex()) {
                    raw[3 * i] = lm.x()
                    raw[3 * i + 1] = lm.y()
                    raw[3 * i + 2] = lm.z()
                }
                val normalized = FeatureExtractor.normalizeHand(raw) ?: continue
                // Slot 0 = right/first detected, slot 1 = left/second (as in Python)
                val handedness = result.handedness().getOrNull(handIdx)?.firstOrNull()
                var slot = if (handedness?.categoryName() == "Right") 0 else 1
                if (used[slot]) slot = 1 - slot
                if (used[slot]) continue
                slots[slot] = normalized
                used[slot] = true
            }
            if (used.none { it }) null else slots
        }

        val output = engine.processFrame(hands, nowMs)
        updateSendTimer(engine, output, nowMs)
        runOnUiThread { render(output) }
    }

    /**
     * Replaces MainActivity.updateTtsTimer(): same arming and flush rules as
     * demo.py, but the finished buffer goes to the CS tablet instead of gTTS.
     */
    private fun updateSendTimer(engine: GesturaEngine, output: EngineOutput, nowMs: Long) {
        val server = ConnectionHolder.server

        // Per-event push. The engine also appends " " after 2 s of no hands
        // without setting confirmed, so a buffer change is sent on its own.
        if (output.confirmed) {
            server?.sendLetter(output.confirmedLabel, output.textBuffer)
            lastSentBuffer = output.textBuffer
            lastLetterTime = nowMs
        } else if (output.textBuffer != lastSentBuffer) {
            server?.sendLetter(" ", output.textBuffer)
            lastSentBuffer = output.textBuffer
        }

        if (lastLetterTime == Long.MIN_VALUE) return
        // Disconnected? Return before clearing, so the phrase survives the outage
        // and flushes once the CS tablet is back.
        if (server == null || !server.isClientConnected) return

        val ready = nowMs - lastLetterTime >= UTTERANCE_DELAY_MS &&
            output.textBuffer.replace(" ", "").length >= MIN_UTTERANCE_CHARS
        if (ready) {
            val text = output.textBuffer.trim()
            engine.clearText()
            lastSentBuffer = ""
            server.sendUtterance(text, "")
            lastLetterTime = nowMs
        }
    }

    // --- rendering -----------------------------------------------------------

    private fun render(output: EngineOutput) {
        tvPrediction.text = output.predictedLabel
        tvMode.text = getString(R.string.mode_format, output.mode.uppercase())
        tvConfidence.text =
            getString(R.string.confidence_format, output.displayConfidence)
        tvTextBuffer.text = getString(R.string.text_format, output.textBuffer)
    }

    private fun showResponse(text: String) {
        tvResponse.text = getString(R.string.response_format, text)
        tvResponse.visibility = View.VISIBLE
        mainHandler.removeCallbacks(hideResponse)
        mainHandler.postDelayed(hideResponse, RESPONSE_VISIBLE_MS)
    }

    private fun renderConnectionState(connected: Boolean) {
        tvStatus.setText(
            if (connected) R.string.status_cs_connected else R.string.status_cs_waiting
        )
    }

    // --- permissions + assets ------------------------------------------------

    private fun hasCameraPermission() = ContextCompat.checkSelfPermission(
        this, Manifest.permission.CAMERA
    ) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<out String>, grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == CAMERA_PERMISSION_CODE && hasCameraPermission()) {
            startCamera()
        } else {
            tvMode.setText(R.string.camera_permission_required)
        }
    }

    private fun readAsset(path: String): String =
        assets.open(path).bufferedReader().use { it.readText() }

    private fun readLabels(path: String): List<String> {
        val arr = JSONObject(readAsset(path)).getJSONArray("classes")
        return List(arr.length()) { arr.getString(it) }
    }

    override fun onDestroy() {
        super.onDestroy()
        mainHandler.removeCallbacks(hideResponse)
        handLandmarker?.close()
        analysisExecutor.shutdown()
        // Camera teardown is activity-scoped; the connection is not.
        if (isFinishing) ConnectionHolder.clear()
    }
}
