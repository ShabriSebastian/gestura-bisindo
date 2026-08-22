package com.gestura.inference

/** Mirrors the Python EngineOutput dataclass (src/inference/engine.py). */
data class EngineOutput(
    val mode: String,                // "idle" | "static" | "dynamic"
    val predictedLabel: String,
    val displayConfidence: Float,
    val confirmed: Boolean,
    val confirmedLabel: String,
    val textBuffer: String,
    val motionScore: Float,
    val dynamicBufferFill: Float,
)
