package net.russiandocs.docproc.inference

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import net.russiandocs.android.engine.AndroidRuntimeConfig
import net.russiandocs.android.engine.SessionCreateMetric
import net.russiandocs.android.engine.XnnpackMode
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.tensors.Dtype
import net.russiandocs.docproc.tensors.NdArray
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Android ONNX Runtime session supporting:
 * - Zero-copy direct `MappedByteBuffer` loading straight from uncompressed APK assets (`noCompress += "onnx"`),
 *   falling back to regular filesystem path loading for File-vs-mmap ablation.
 * - Optional XNNPACK execution provider (configurable for static detectors vs all models).
 * - Optional CPU memory arena toggling and per-session creation/first-run telemetry.
 */
public class Session(
    modelPath: String,
    public val device: Device,
    intraOpThreads: Int,
) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputNames: List<String>
    private val inputTypes: Map<String, OnnxJavaType>
    private val modelKey: String = extractModelKey(modelPath)
    private var firstRunRecorded = false

    public val outputNames: List<String>

    init {
        val t0 = System.nanoTime()
        val options = OrtSession.SessionOptions()
        var usedXnnpack = false
        var sourceLabel = "file"
        try {
            val threads = if (intraOpThreads > 0) intraOpThreads else 2
            options.setIntraOpNumThreads(threads)
            if (intraOpThreads > 0) {
                options.setInterOpNumThreads(1)
            }
            if (AndroidRuntimeConfig.disableCpuMemArena) {
                options.setCPUArenaAllocator(false)
                options.setMemoryPatternOptimization(false)
            }
            val isDynamicOcr = modelKey.startsWith("OCR/")
            // ORT 1.21.1 XNNPACK EP collapses dynamic batch=28 to (1, 1) on MobileNetV2 GlobalAveragePool
            // (Glare/Blur shared 28-tile quality batch), so keep those two on standard CPU EP.
            val isDynamicBatchQuality = modelKey == "Glare" || modelKey == "Blur"
            val wantXnnpack = when (AndroidRuntimeConfig.xnnpackMode) {
                XnnpackMode.OFF -> false
                XnnpackMode.DETECTORS_ONLY -> !isDynamicOcr && !isDynamicBatchQuality
                XnnpackMode.ALL -> !isDynamicBatchQuality
            }
            if (wantXnnpack) {
                // XNNPACK manages its own thread pool; keep ORT intra-op at 1 to avoid thread oversubscription.
                options.setIntraOpNumThreads(1)
                options.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                usedXnnpack = true
            }

            val assetPath = if (AndroidRuntimeConfig.useMmap) AndroidRuntimeConfig.toAssetPath(modelPath) else null
            val assets = AndroidRuntimeConfig.assetManager
            session = if (assetPath != null && assets != null) {
                sourceLabel = "mmap"
                val buf = assets.openFd(assetPath).use { afd ->
                    FileInputStream(afd.fileDescriptor).use { fis ->
                        fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                    }
                }
                env.createSession(buf, options)
            } else {
                env.createSession(modelPath, options)
            }
        } finally {
            options.close()
        }

        inputNames = session.inputNames.toList()
        inputTypes = session.inputInfo.mapValues { (_, info) ->
            (info.info as TensorInfo).type
        }
        outputNames = session.outputNames.toList()

        val createMs = (System.nanoTime() - t0) / 1e6
        AndroidRuntimeConfig.sessionsCreated.incrementAndGet()
        AndroidRuntimeConfig.createMetrics.add(
            SessionCreateMetric(
                modelKey = modelKey,
                source = sourceLabel,
                createMs = createMs,
                xnnpack = usedXnnpack,
            ),
        )
    }

    public fun run(inputs: List<NdArray>): List<NdArray> {
        require(inputs.size == inputNames.size) {
            "inference: model wants ${inputNames.size} inputs, got ${inputs.size}"
        }

        val t0 = if (!firstRunRecorded) System.nanoTime() else 0L
        val feeds = LinkedHashMap<String, OnnxTensor>(inputs.size)
        try {
            for ((i, name) in inputNames.withIndex()) {
                feeds[name] = toTensor(name, inputs[i], inputTypes.getValue(name))
            }

            session.run(feeds).use { outputs ->
                if (!firstRunRecorded) {
                    firstRunRecorded = true
                    val ms = (System.nanoTime() - t0) / 1e6
                    AndroidRuntimeConfig.firstRunMs.putIfAbsent(modelKey, ms)
                }
                return outputNames.map { name ->
                    fromTensor(
                        outputs.get(name).orElseThrow {
                            IllegalStateException(
                                "inference: model declared output $name but did not return it",
                            )
                        } as OnnxTensor,
                    )
                }
            }
        } finally {
            feeds.values.forEach { it.close() }
        }
    }

    private fun toTensor(name: String, array: NdArray, want: OnnxJavaType): OnnxTensor {
        val shape = array.shape.map { it.toLong() }.toLongArray()
        return when (want) {
            OnnxJavaType.FLOAT -> {
                val values = when (array.dtype) {
                    Dtype.FLOAT32 -> array.asFloat32()
                    Dtype.UINT8 -> FloatArray(array.length) { i ->
                        (array.data[i].toInt() and 0xff).toFloat()
                    }
                    Dtype.FLOAT64 -> {
                        val src = array.asFloat64()
                        FloatArray(src.size) { src[it].toFloat() }
                    }
                    else -> throw IllegalStateException(
                        "inference: $name wants float32, cannot cast from ${array.dtype}",
                    )
                }
                OnnxTensor.createTensor(env, java.nio.FloatBuffer.wrap(values), shape)
            }

            OnnxJavaType.UINT8 -> {
                val values = when (array.dtype) {
                    Dtype.UINT8 -> array.asUInt8()
                    else -> throw IllegalStateException(
                        "inference: $name wants uint8, cannot cast from ${array.dtype}",
                    )
                }
                OnnxTensor.createTensor(env, ByteBuffer.wrap(values), shape, OnnxJavaType.UINT8)
            }

            OnnxJavaType.INT64 -> {
                val values = when (array.dtype) {
                    Dtype.INT64 -> array.asInt64()
                    else -> throw IllegalStateException(
                        "inference: $name wants int64, cannot cast from ${array.dtype}",
                    )
                }
                OnnxTensor.createTensor(env, java.nio.LongBuffer.wrap(values), shape)
            }

            else -> throw IllegalStateException("inference: $name declares unsupported type $want")
        }
    }

    private fun fromTensor(tensor: OnnxTensor): NdArray {
        val info = tensor.info
        val shape = info.shape.map { it.toInt() }.toIntArray()
        val buffer = tensor.byteBuffer.order(ByteOrder.LITTLE_ENDIAN)
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)
        return when (info.type) {
            OnnxJavaType.FLOAT -> NdArray(bytes, shape, Dtype.FLOAT32, 4)
            OnnxJavaType.DOUBLE -> NdArray(bytes, shape, Dtype.FLOAT64, 8)
            OnnxJavaType.UINT8, OnnxJavaType.INT8 -> NdArray(bytes, shape, Dtype.UINT8, 1)
            OnnxJavaType.INT64 -> NdArray(bytes, shape, Dtype.INT64, 8)
            else -> throw IllegalStateException("inference: unsupported output type ${info.type}")
        }
    }

    override fun close() {
        session.close()
    }

    private companion object {
        fun extractModelKey(path: String): String {
            val norm = path.replace('\\', '/')
            val marker = "/models/"
            val idx = norm.indexOf(marker)
            if (idx >= 0) {
                val sub = norm.substring(idx + marker.length)
                val onnxIdx = sub.indexOf("/ONNX/")
                return if (onnxIdx >= 0) sub.substring(0, onnxIdx) else sub
            }
            return norm.substringAfterLast('/')
        }
    }
}
