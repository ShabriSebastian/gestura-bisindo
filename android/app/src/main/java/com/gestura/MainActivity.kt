package com.gestura

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.SystemClock
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import android.widget.Button
import android.widget.TextView
import com.gestura.inference.EngineOutput
import com.gestura.inference.FeatureExtractor
import com.gestura.inference.GesturaConfig
import com.gestura.inference.GesturaEngine
import com.gestura.inference.TFLiteModel
import com.gestura.tts.TTSManager
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import org.json.JSONObject
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    companion object {
        private const val CAMERA_PERMISSION_CODE = 10
        private const val ASSET_DIR = "gestura"
        private const val HAND_LANDMARKER_ASSET = "hand_landmarker.task"
        private const val TTS_DELAY_MS = 3000L
        private const val MIN_SPEAK_CHARS = 2
    }

    private lateinit var previewView: PreviewView
    private lateinit var tvPrediction: TextView
    private lateinit var tvMode: TextView
    private lateinit var tvConfidence: TextView
    private lateinit var tvTextBuffer: TextView

    private lateinit var config: GesturaConfig
    private lateinit var engine: GesturaEngine
    private lateinit var ttsManager: TTSManager
    private var handLandmarker: HandLandmarker? = null
    private val analysisExecutor = Executors.newSingleThreadExecutor()

    private var lastLetterTime = Long.MIN_VALUE

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        tvPrediction = findViewById(R.id.tvPrediction)
        tvMode = findViewById(R.id.tvMode)
        tvConfidence = findViewById(R.id.tvConfidence)
        tvTextBuffer = findViewById(R.id.tvTextBuffer)
        findViewById<Button>(R.id.btnClear).setOnClickListener { engine.clearText() }

        config = GesturaConfig.fromJson(readAsset("$ASSET_DIR/feature_config.json"))
        engine = GesturaEngine(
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
        ttsManager = TTSManager(this)
        setupHandLandmarker()

        if (hasCameraPermission()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(
                this, arrayOf(Manifest.permission.CAMERA), CAMERA_PERMISSION_CODE
            )
        }
    }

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
        val nowMs = SystemClock.elapsedRealtime()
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
        updateTtsTimer(output, nowMs)
        runOnUiThread { render(output) }
    }

    /** Same auto-speak timer as demo.py update_tts(). */
    private fun updateTtsTimer(output: EngineOutput, nowMs: Long) {
        if (output.confirmed) lastLetterTime = nowMs
        if (lastLetterTime == Long.MIN_VALUE) return
        val ready = nowMs - lastLetterTime >= TTS_DELAY_MS &&
            output.textBuffer.replace(" ", "").length >= MIN_SPEAK_CHARS &&
            !ttsManager.isSpeaking
        if (ready) {
            ttsManager.speak(output.textBuffer.trim())
            engine.clearText()
            lastLetterTime = nowMs
        }
    }

    private fun render(output: EngineOutput) {
        tvPrediction.text = output.predictedLabel
        tvMode.text = getString(R.string.mode_format, output.mode.uppercase())
        tvConfidence.text =
            getString(R.string.confidence_format, output.displayConfidence)
        tvTextBuffer.text = getString(R.string.text_format, output.textBuffer)
    }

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
            tvMode.text = getString(R.string.camera_permission_required)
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
        ttsManager.shutdown()
        handLandmarker?.close()
        analysisExecutor.shutdown()
    }
}
