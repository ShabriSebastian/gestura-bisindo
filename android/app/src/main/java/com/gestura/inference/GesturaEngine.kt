package com.gestura.inference

import kotlin.math.sqrt

/**
 * Stateful inference engine — mirrors src/inference/engine.py 1:1.
 *
 * landmarks input: 2 hands x 63 floats, already normalized via
 * FeatureExtractor.normalizeHand (same distribution as training data);
 * missing hand slot = all zeros. Pass null when no hands are detected.
 * Time is injected in milliseconds (SystemClock.elapsedRealtime() in prod).
 */
class GesturaEngine(
    private val config: GesturaConfig,
    private val staticModel: TFLiteModel,
    private val dynamicModel: TFLiteModel,
) {
    companion object {
        const val MODE_IDLE = "idle"
        const val MODE_STATIC = "static"
        const val MODE_DYNAMIC = "dynamic"
        const val NO_HANDS_SPACE_MS = 2000L
        const val MOTION_WINDOW = 5
    }

    private var prevLandmarks: Array<FloatArray>? = null
    private val motionBuffer = ArrayDeque<Float>()
    private val staticPredBuffer = ArrayDeque<Pair<String, Float>>()
    private val dynamicFrameBuffer = ArrayDeque<FloatArray>()  // per-frame static features
    private val dynamicMotionBuffer = ArrayDeque<Float>()
    private var lastConfirmedTime = Long.MIN_VALUE
    private var noHandsSince: Long? = null
    private var lastDynamicPred = Pair("", 0f)

    var textBuffer = ""
        private set
    var currentMode = MODE_IDLE
        private set

    fun backspace() {
        if (textBuffer.isNotEmpty()) textBuffer = textBuffer.dropLast(1)
    }

    fun clearText() {
        textBuffer = ""
    }

    fun resetState() {
        prevLandmarks = null
        motionBuffer.clear()
        staticPredBuffer.clear()
        clearDynamicBuffers()
        lastConfirmedTime = Long.MIN_VALUE
        noHandsSince = null
        textBuffer = ""
        currentMode = MODE_IDLE
    }

    private fun clearDynamicBuffers() {
        dynamicFrameBuffer.clear()
        dynamicMotionBuffer.clear()
        lastDynamicPred = Pair("", 0f)
    }

    fun processFrame(landmarks: Array<FloatArray>?, nowMs: Long): EngineOutput {
        if (landmarks == null) return idleStep(nowMs)

        noHandsSince = null
        val prev = prevLandmarks
        val motion = if (prev != null) meanDisplacement(landmarks, prev) else 0f
        prevLandmarks = landmarks
        pushBounded(motionBuffer, motion, MOTION_WINDOW)
        val smoothed = motionBuffer.sum() / motionBuffer.size

        return if (smoothed < config.motionThreshold) {
            staticStep(landmarks, smoothed, nowMs)
        } else {
            dynamicStep(landmarks, smoothed, nowMs)
        }
    }

    private fun idleStep(nowMs: Long): EngineOutput {
        prevLandmarks = null
        pushBounded(motionBuffer, 0f, MOTION_WINDOW)
        clearDynamicBuffers()  // a hands-gone gap breaks sequence continuity

        val since = noHandsSince
        if (since == null) {
            noHandsSince = nowMs
        } else if (
            nowMs - since >= NO_HANDS_SPACE_MS &&
            textBuffer.isNotEmpty() && !textBuffer.endsWith(" ")
        ) {
            textBuffer += " "
        }
        return output(MODE_IDLE)
    }

    private fun staticStep(
        landmarks: Array<FloatArray>, smoothed: Float, nowMs: Long,
    ): EngineOutput {
        clearDynamicBuffers()  // motion burst ended; don't stitch bursts

        val features = FeatureExtractor.extractStatic(landmarks)
        val (label, conf) = staticModel.predict(features)
        pushBounded(staticPredBuffer, Pair(label, conf), config.confirmWindow)

        val dominant = dominantLabel()
        val dominantEntries = staticPredBuffer.filter { it.first == dominant }
        val rolling = dominantEntries.size.toFloat() / config.confirmWindow
        val meanConf =
            if (dominantEntries.isEmpty()) 0f
            else dominantEntries.map { it.second }.sum() / dominantEntries.size

        var confirmedLabel = ""
        if (
            rolling >= config.confirmFrames.toFloat() / config.confirmWindow &&
            meanConf >= config.confirmConfidence &&
            cooldownOver(nowMs)
        ) {
            confirmedLabel = dominant
            textBuffer += dominant
            lastConfirmedTime = nowMs
        }
        return output(MODE_STATIC, dominant, rolling, confirmedLabel, smoothed)
    }

    private fun dynamicStep(
        landmarks: Array<FloatArray>, smoothed: Float, nowMs: Long,
    ): EngineOutput {
        staticPredBuffer.clear()  // static votes are stale once moving

        pushBounded(
            dynamicFrameBuffer, FeatureExtractor.extractStatic(landmarks), config.seqLen
        )
        pushBounded(dynamicMotionBuffer, smoothed, config.seqLen)

        var confirmedLabel = ""
        var (label, conf) = lastDynamicPred
        if (
            dynamicFrameBuffer.size == config.seqLen &&
            dynamicMotionBuffer.all { it >= config.motionThreshold }
        ) {
            val sequence = FeatureExtractor.extractDynamic(
                dynamicFrameBuffer.toList(), config.seqLen
            )
            val pred = dynamicModel.predictSequence(sequence)
            label = pred.first
            conf = pred.second
            lastDynamicPred = pred

            if (conf >= config.dynamicConfidence && cooldownOver(nowMs)) {
                confirmedLabel = label
                textBuffer += label
                lastConfirmedTime = nowMs
                clearDynamicBuffers()
            }
        }
        return output(MODE_DYNAMIC, label, conf, confirmedLabel, smoothed)
    }

    private fun output(
        mode: String,
        predictedLabel: String = "",
        displayConfidence: Float = 0f,
        confirmedLabel: String = "",
        motionScore: Float = 0f,
    ): EngineOutput {
        currentMode = mode
        return EngineOutput(
            mode = mode,
            predictedLabel = predictedLabel,
            displayConfidence = displayConfidence,
            confirmed = confirmedLabel.isNotEmpty(),
            confirmedLabel = confirmedLabel,
            textBuffer = textBuffer,
            motionScore = motionScore,
            dynamicBufferFill = dynamicFrameBuffer.size.toFloat() / config.seqLen,
        )
    }

    private fun cooldownOver(nowMs: Long): Boolean =
        lastConfirmedTime == Long.MIN_VALUE ||
            nowMs - lastConfirmedTime >= config.confirmCooldownMs

    /** Most common label in the vote buffer; ties broken by most recent. */
    private fun dominantLabel(): String {
        if (staticPredBuffer.isEmpty()) return ""
        val counts = staticPredBuffer.groupingBy { it.first }.eachCount()
        val best = counts.values.max()
        return staticPredBuffer.last { counts[it.first] == best }.first
    }

    private fun meanDisplacement(cur: Array<FloatArray>, prev: Array<FloatArray>): Float {
        var total = 0f
        var count = 0
        for (h in 0 until 2) {
            for (i in 0 until FeatureExtractor.LANDMARKS_PER_HAND) {
                val dx = cur[h][3 * i] - prev[h][3 * i]
                val dy = cur[h][3 * i + 1] - prev[h][3 * i + 1]
                val dz = cur[h][3 * i + 2] - prev[h][3 * i + 2]
                total += sqrt(dx * dx + dy * dy + dz * dz)
                count++
            }
        }
        return total / count
    }

    private fun <T> pushBounded(deque: ArrayDeque<T>, item: T, maxSize: Int) {
        deque.addLast(item)
        while (deque.size > maxSize) deque.removeFirst()
    }
}
