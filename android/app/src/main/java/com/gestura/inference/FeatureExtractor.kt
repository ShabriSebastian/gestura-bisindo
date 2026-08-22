package com.gestura.inference

import kotlin.math.acos
import kotlin.math.sqrt

/**
 * Mirrors src/features/static_features.py and dynamic_features.py exactly.
 *
 * Pure Kotlin (no Android/MediaPipe imports) so FeatureExtractorTest can verify
 * parity with Python on the JVM. A hand is a FloatArray of 63 values
 * (21 landmarks x xyz); landmark i is at indices [3i, 3i+1, 3i+2].
 */
object FeatureExtractor {

    const val STATIC_FEATURE_DIM = 162
    const val LANDMARKS_PER_HAND = 21
    const val HAND_DIM = LANDMARKS_PER_HAND * 3

    // (MCP, fingertip) per finger: thumb, index, middle, ring, pinky
    private val FINGERS = arrayOf(
        intArrayOf(2, 4), intArrayOf(5, 8), intArrayOf(9, 12),
        intArrayOf(13, 16), intArrayOf(17, 20),
    )
    private val FINGERTIPS = intArrayOf(4, 8, 12, 16, 20)
    private val ADJACENT_TIP_PAIRS = arrayOf(
        intArrayOf(4, 8), intArrayOf(8, 12), intArrayOf(12, 16), intArrayOf(16, 20),
    )
    private val BASE_MCPS = intArrayOf(2, 5, 9, 13, 17)

    private fun x(hand: FloatArray, i: Int) = hand[3 * i]
    private fun y(hand: FloatArray, i: Int) = hand[3 * i + 1]
    private fun z(hand: FloatArray, i: Int) = hand[3 * i + 2]

    private fun sub(hand: FloatArray, a: Int, b: Int) = floatArrayOf(
        x(hand, a) - x(hand, b), y(hand, a) - y(hand, b), z(hand, a) - z(hand, b),
    )

    private fun norm(v: FloatArray): Float =
        sqrt((v[0].toDouble() * v[0] + v[1].toDouble() * v[1] + v[2].toDouble() * v[2])).toFloat()

    private fun dist(hand: FloatArray, a: Int, b: Int): Float = norm(sub(hand, a, b))

    /** Angle in radians between two vectors; 0 if either is degenerate. */
    private fun angle(v1: FloatArray, v2: FloatArray): Float {
        val n1 = norm(v1)
        val n2 = norm(v2)
        if (n1 < 1e-8f || n2 < 1e-8f) return 0f
        val dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]
        return acos((dot / (n1 * n2)).coerceIn(-1f, 1f))
    }

    /**
     * Wrist-origin translate + scale by wrist->middle-MCP distance.
     * Mirrors hands.normalize_hand (Python). Returns null when degenerate.
     * Must be applied to raw MediaPipe world landmarks before the engine —
     * training data was normalized this way.
     */
    fun normalizeHand(hand: FloatArray): FloatArray? {
        val out = FloatArray(HAND_DIM)
        val wx = hand[0]
        val wy = hand[1]
        val wz = hand[2]
        for (i in 0 until LANDMARKS_PER_HAND) {
            out[3 * i] = hand[3 * i] - wx
            out[3 * i + 1] = hand[3 * i + 1] - wy
            out[3 * i + 2] = hand[3 * i + 2] - wz
        }
        val scale = dist(out, 9, 0)
        if (scale < 1e-6f) return null
        for (i in out.indices) out[i] /= scale
        return out
    }

    /** Derived features for one hand: 5 distances + 4 distances + 5 curls + 4 spreads. */
    private fun handDerived(hand: FloatArray): FloatArray {
        val out = FloatArray(18)
        if (hand.all { it == 0f }) return out

        var k = 0
        for (tip in FINGERTIPS) out[k++] = dist(hand, tip, 0)
        for (pair in ADJACENT_TIP_PAIRS) out[k++] = dist(hand, pair[0], pair[1])
        // Curl: angle at MCP between (wrist->MCP) and (MCP->tip)
        for (finger in FINGERS) {
            out[k++] = angle(sub(hand, finger[0], 0), sub(hand, finger[1], finger[0]))
        }
        // Spread: angle between adjacent base vectors (wrist->MCP)
        for (i in 0 until BASE_MCPS.size - 1) {
            out[k++] = angle(sub(hand, BASE_MCPS[i], 0), sub(hand, BASE_MCPS[i + 1], 0))
        }
        return out
    }

    /**
     * hands[0] = right/first hand (63 floats), hands[1] = left/second (zeros if
     * missing). Output layout identical to Python: raw 126, then per group
     * R-then-L: distances(10), adjacents(8), curls(10), spreads(8).
     */
    fun extractStatic(hands: Array<FloatArray>): FloatArray {
        require(hands.size == 2 && hands[0].size == HAND_DIM && hands[1].size == HAND_DIM) {
            "expected 2 hands of $HAND_DIM floats"
        }
        val out = FloatArray(STATIC_FEATURE_DIM)
        hands[0].copyInto(out, 0)
        hands[1].copyInto(out, HAND_DIM)

        val r = handDerived(hands[0])
        val l = handDerived(hands[1])
        var k = 126
        for (i in 0 until 5) out[k++] = r[i]          // dist R
        for (i in 0 until 5) out[k++] = l[i]          // dist L
        for (i in 5 until 9) out[k++] = r[i]          // adj R
        for (i in 5 until 9) out[k++] = l[i]          // adj L
        for (i in 9 until 14) out[k++] = r[i]         // curl R
        for (i in 9 until 14) out[k++] = l[i]         // curl L
        for (i in 14 until 18) out[k++] = r[i]        // spread R
        for (i in 14 until 18) out[k++] = l[i]        // spread L
        return out
    }

    /**
     * frames: exactly seqLen per-frame static feature vectors (162 each).
     * Output (seqLen, 324): static features + velocity (frame 0 velocity = 0).
     */
    fun extractDynamic(frames: List<FloatArray>, seqLen: Int): Array<FloatArray> {
        require(frames.size == seqLen) { "expected exactly $seqLen frames, got ${frames.size}" }
        return Array(seqLen) { t ->
            val row = FloatArray(2 * STATIC_FEATURE_DIM)
            frames[t].copyInto(row, 0)
            if (t > 0) {
                for (i in 0 until STATIC_FEATURE_DIM) {
                    row[STATIC_FEATURE_DIM + i] = frames[t][i] - frames[t - 1][i]
                }
            }
            row
        }
    }
}
