package com.gestura.inference

import android.content.Context
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import org.tensorflow.lite.Interpreter

/**
 * Wraps one .tflite classifier from assets/gestura/.
 *
 * lstm/gru models contain flex ops; they run because
 * tensorflow-lite-select-tf-ops is on the classpath (see app/build.gradle).
 */
class TFLiteModel(
    context: Context,
    fileName: String,
    private val labels: List<String>,
) {
    private val interpreter = Interpreter(loadAsset(context, fileName))

    /** Static models: input (1, featureDim) -> (label, confidence). */
    fun predict(input: FloatArray): Pair<String, Float> {
        val output = Array(1) { FloatArray(labels.size) }
        interpreter.run(arrayOf(input), output)
        return top(output[0])
    }

    /** Dynamic models: input (1, seqLen, featureDim) -> (label, confidence). */
    fun predictSequence(input: Array<FloatArray>): Pair<String, Float> {
        val output = Array(1) { FloatArray(labels.size) }
        interpreter.run(arrayOf(input), output)
        return top(output[0])
    }

    private fun top(probs: FloatArray): Pair<String, Float> {
        var best = 0
        for (i in probs.indices) if (probs[i] > probs[best]) best = i
        return labels[best] to probs[best]
    }

    fun close() = interpreter.close()

    companion object {
        private fun loadAsset(context: Context, fileName: String): MappedByteBuffer {
            context.assets.openFd("gestura/$fileName").use { fd ->
                fd.createInputStream().channel.use { channel ->
                    return channel.map(
                        FileChannel.MapMode.READ_ONLY,
                        fd.startOffset,
                        fd.declaredLength,
                    )
                }
            }
        }
    }
}
