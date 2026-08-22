package com.gestura.inference

import org.json.JSONObject

/**
 * Parsed feature_config.json — the single source of truth for inference
 * parameters, produced by the Python export pipeline (export.py). No
 * inference value is hardcoded in Kotlin.
 */
data class GesturaConfig(
    val staticFeatureDim: Int,
    val dynamicFeatureDim: Int,
    val seqLen: Int,
    val staticLabels: List<String>,
    val dynamicLabels: List<String>,
    val motionThreshold: Float,
    val confirmFrames: Int,
    val confirmWindow: Int,
    val confirmConfidence: Float,
    val dynamicConfidence: Float,
    val confirmCooldownMs: Long,
    val defaultStaticModel: String,
    val defaultDynamicModel: String,
) {
    companion object {
        fun fromJson(json: String): GesturaConfig {
            val o = JSONObject(json)
            fun labels(key: String): List<String> {
                val arr = o.getJSONArray(key)
                return List(arr.length()) { arr.getString(it) }
            }
            return GesturaConfig(
                staticFeatureDim = o.getInt("static_feature_dim"),
                dynamicFeatureDim = o.getInt("dynamic_feature_dim"),
                seqLen = o.getInt("seq_len"),
                staticLabels = labels("static_labels"),
                dynamicLabels = labels("dynamic_labels"),
                motionThreshold = o.getDouble("motion_threshold").toFloat(),
                confirmFrames = o.getInt("confirm_frames"),
                confirmWindow = o.getInt("confirm_window"),
                confirmConfidence = o.getDouble("confirm_confidence").toFloat(),
                dynamicConfidence = o.getDouble("dynamic_confidence").toFloat(),
                confirmCooldownMs = o.getLong("confirm_cooldown_ms"),
                defaultStaticModel = o.getString("default_static_model"),
                defaultDynamicModel = o.getString("default_dynamic_model"),
            )
        }
    }
}
