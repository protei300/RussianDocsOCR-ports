package net.russiandocs.android.scanner

import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Week 1 Screen PAD MVP — Android Active Capture state machine (1.5 s hard budget).
 *
 * Implements Section 2.2 of the Two-Professors Document PAD consensus:
 * `PRECHECK -> BASELINE (OFF1, OFF2) -> TORCH_SETTLE -> MEASURE_ON (ON1, ON2) -> RECOVERY (OFF3) -> DECIDE`.
 *
 * Safety invariants:
 * - Hard wall-clock timeout of [ActivePadConfig.maxDurationMs] (1500 ms) — never auto-extends.
 * - Torch is unconditionally switched off and AE lock released on every exit path
 *   (completion, timeout, cancel, or hardware error).
 * - Specular cover-glare windows (`luma >= 242` or clipped) are masked out before computing
 *   diffuse torch response; if too few valid windows remain, returns [ActivePadStatus.INCONCLUSIVE_SATURATED].
 */
enum class ActivePadState {
    IDLE,
    PRECHECK,
    BASELINE,
    TORCH_SETTLE,
    MEASURE_ON,
    RECOVERY,
    DECIDE,
    DONE,
}

enum class ActivePadStatus {
    OBSERVED,
    NOT_APPLICABLE_NO_TORCH,
    INCONCLUSIVE_MOTION,
    INCONCLUSIVE_SATURATED,
    INCONCLUSIVE_RECOVERY,
    INCONCLUSIVE_TIMEOUT,
    CANCELLED,
}

interface ActivePadHardware {
    val hasFlashUnit: Boolean
    fun setTorch(enabled: Boolean)
    fun setAeLock(locked: Boolean)
}

data class ActivePadConfig(
    val maxDurationMs: Long = 1500L,
    val torchSettleMs: Long = 180L,
    val recoverySettleMs: Long = 120L,
    val gridRows: Int = 6,
    val gridCols: Int = 6,
    val maxOffOffMad: Double = 8.0,
    val maxOnOnMad: Double = 10.0,
    val maxRecoveryError: Double = 10.0,
    val specularMaskLuma: Double = 242.0,
    val minValidWindows: Int = 12,
)

data class LumaGridFrame(
    val timestampMs: Long,
    val rows: Int,
    val cols: Int,
    val windowMean: DoubleArray,
    val windowClipped: BooleanArray,
) {
    val windowCount: Int get() = rows * cols
}

data class ActivePadMetrics(
    val durationMs: Long,
    val offOffMad: Double,
    val onOnMad: Double,
    val recoveryError: Double,
    val torchDeltaLuma: Double,
    val torchSnr: Double,
    val validWindows: Int,
    val totalWindows: Int,
    val clippedOnFraction: Double,
)

data class ActivePadResult(
    val status: ActivePadStatus,
    val metrics: ActivePadMetrics?,
    val reason: String,
)

object ActivePadSampler {

    /**
     * Samples an inner-70% `rows x cols` grid directly from a CameraX Y-plane without allocating
     * an intermediate Bitmap or full-frame copy.
     */
    fun sampleLumaGrid(
        yPlane: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int,
        timestampMs: Long,
        rows: Int = 6,
        cols: Int = 6,
        clipThreshold: Int = 245,
        clipFracLimit: Double = 0.20,
    ): LumaGridFrame {
        val totalWin = rows * cols
        val means = DoubleArray(totalWin)
        val clipped = BooleanArray(totalWin)
        if (width <= 0 || height <= 0 || rowStride <= 0 || pixelStride <= 0) {
            return LumaGridFrame(timestampMs, rows, cols, means, clipped)
        }
        val limit = yPlane.limit()
        val xStart = (width * 0.15).toInt().coerceIn(0, width - 1)
        val xEnd = (width * 0.85).toInt().coerceIn(xStart + 1, width)
        val yStart = (height * 0.15).toInt().coerceIn(0, height - 1)
        val yEnd = (height * 0.85).toInt().coerceIn(yStart + 1, height)
        val spanW = xEnd - xStart
        val spanH = yEnd - yStart
        val step = max(1, min(spanW, spanH) / 96)

        for (r in 0 until rows) {
            val wy0 = yStart + (r * spanH) / rows
            val wy1 = yStart + ((r + 1) * spanH) / rows
            for (c in 0 until cols) {
                val wx0 = xStart + (c * spanW) / cols
                val wx1 = xStart + ((c + 1) * spanW) / cols
                var sum = 0L
                var cnt = 0
                var clipCnt = 0
                var y = wy0
                while (y < wy1) {
                    val rowOff = y * rowStride
                    var x = wx0
                    while (x < wx1) {
                        val idx = rowOff + x * pixelStride
                        if (idx in 0 until limit) {
                            val v = yPlane.get(idx).toInt() and 0xFF
                            sum += v
                            cnt++
                            if (v >= clipThreshold) clipCnt++
                        }
                        x += step
                    }
                    y += step
                }
                val wi = r * cols + c
                if (cnt > 0) {
                    means[wi] = sum.toDouble() / cnt.toDouble()
                    clipped[wi] = (clipCnt.toDouble() / cnt.toDouble()) >= clipFracLimit
                }
            }
        }
        return LumaGridFrame(timestampMs, rows, cols, means, clipped)
    }
}

class ActivePadStateMachine(
    private val hardware: ActivePadHardware,
    private val config: ActivePadConfig = ActivePadConfig(),
) {
    var state: ActivePadState = ActivePadState.IDLE
        private set

    private var startMs: Long = 0L
    private var torchOnAtMs: Long = 0L
    private var torchOffAtMs: Long = 0L
    private var torchActive: Boolean = false
    private var aeLocked: Boolean = false

    private var off1: LumaGridFrame? = null
    private var off2: LumaGridFrame? = null
    private var on1: LumaGridFrame? = null
    private var on2: LumaGridFrame? = null
    private var off3: LumaGridFrame? = null

    fun start(nowMs: Long): ActivePadResult? {
        resetBuffers()
        startMs = nowMs
        state = ActivePadState.PRECHECK
        if (!hardware.hasFlashUnit) {
            state = ActivePadState.DONE
            return ActivePadResult(
                status = ActivePadStatus.NOT_APPLICABLE_NO_TORCH,
                metrics = null,
                reason = "Устройство без вспышки: активная проверка не применима",
            )
        }
        try {
            hardware.setAeLock(true)
            aeLocked = true
            state = ActivePadState.BASELINE
            return null
        } catch (e: Throwable) {
            releaseHardwareSafely()
            state = ActivePadState.DONE
            return ActivePadResult(
                status = ActivePadStatus.INCONCLUSIVE_RECOVERY,
                metrics = null,
                reason = "Не удалось зафиксировать экспозицию: ${e.message ?: "error"}",
            )
        }
    }

    fun cancel(): ActivePadResult {
        releaseHardwareSafely()
        state = ActivePadState.DONE
        return ActivePadResult(
            status = ActivePadStatus.CANCELLED,
            metrics = null,
            reason = "Активный захват отменён",
        )
    }

    fun onFrame(frame: LumaGridFrame): ActivePadResult? {
        if (state == ActivePadState.IDLE || state == ActivePadState.DONE) {
            return null
        }
        val elapsed = frame.timestampMs - startMs
        if (elapsed > config.maxDurationMs) {
            releaseHardwareSafely()
            state = ActivePadState.DONE
            return ActivePadResult(
                status = ActivePadStatus.INCONCLUSIVE_TIMEOUT,
                metrics = null,
                reason = "Превышен лимит активного захвата (${elapsed} мс > ${config.maxDurationMs} мс)",
            )
        }

        return try {
            when (state) {
                ActivePadState.BASELINE -> {
                    if (off1 == null) {
                        off1 = frame
                        null
                    } else {
                        off2 = frame
                        hardware.setTorch(true)
                        torchActive = true
                        torchOnAtMs = frame.timestampMs
                        state = ActivePadState.TORCH_SETTLE
                        null
                    }
                }
                ActivePadState.TORCH_SETTLE -> {
                    if (frame.timestampMs - torchOnAtMs >= config.torchSettleMs) {
                        on1 = frame
                        state = ActivePadState.MEASURE_ON
                    }
                    null
                }
                ActivePadState.MEASURE_ON -> {
                    on2 = frame
                    hardware.setTorch(false)
                    torchActive = false
                    torchOffAtMs = frame.timestampMs
                    state = ActivePadState.RECOVERY
                    null
                }
                ActivePadState.RECOVERY -> {
                    if (frame.timestampMs - torchOffAtMs >= config.recoverySettleMs) {
                        off3 = frame
                        state = ActivePadState.DECIDE
                        val result = evaluateBurst(frame.timestampMs)
                        releaseHardwareSafely()
                        state = ActivePadState.DONE
                        result
                    } else {
                        null
                    }
                }
                else -> null
            }
        } catch (e: Throwable) {
            releaseHardwareSafely()
            state = ActivePadState.DONE
            ActivePadResult(
                status = ActivePadStatus.INCONCLUSIVE_RECOVERY,
                metrics = null,
                reason = "Сбой управления камерой: ${e.message ?: "error"}",
            )
        }
    }

    private fun evaluateBurst(endMs: Long): ActivePadResult {
        val fOff1 = off1!!
        val fOff2 = off2!!
        val fOn1 = on1!!
        val fOn2 = on2!!
        val fOff3 = off3!!
        val n = minOf(fOff1.windowCount, fOff2.windowCount, fOn1.windowCount, fOn2.windowCount, fOff3.windowCount)
        if (n <= 0) {
            return ActivePadResult(ActivePadStatus.INCONCLUSIVE_SATURATED, null, "Пустая сетка окон")
        }

        val offDiffs = ArrayList<Double>(n)
        val onDiffs = ArrayList<Double>(n)
        val deltas = ArrayList<Double>(n)
        val recDiffs = ArrayList<Double>(n)
        var clippedOnCount = 0

        for (i in 0 until n) {
            val isClippedOn =
                fOn1.windowClipped[i] ||
                    fOn2.windowClipped[i] ||
                    fOn1.windowMean[i] >= config.specularMaskLuma ||
                    fOn2.windowMean[i] >= config.specularMaskLuma
            if (isClippedOn) {
                clippedOnCount++
                continue
            }
            offDiffs += abs(fOff2.windowMean[i] - fOff1.windowMean[i])
            onDiffs += abs(fOn2.windowMean[i] - fOn1.windowMean[i])
            val baseMean = 0.5 * (fOff1.windowMean[i] + fOff2.windowMean[i])
            val onMean = 0.5 * (fOn1.windowMean[i] + fOn2.windowMean[i])
            deltas += (onMean - baseMean)
            recDiffs += abs(fOff3.windowMean[i] - fOff1.windowMean[i])
        }

        val validCount = deltas.size
        val clippedFrac = clippedOnCount.toDouble() / n.toDouble()
        val offMad = median(offDiffs)
        val onMad = median(onDiffs)
        val recErr = median(recDiffs)
        val deltaLuma = median(deltas)
        val snr = deltaLuma / max(1.0, offMad)

        val metrics = ActivePadMetrics(
            durationMs = max(0L, endMs - startMs),
            offOffMad = offMad,
            onOnMad = onMad,
            recoveryError = recErr,
            torchDeltaLuma = deltaLuma,
            torchSnr = snr,
            validWindows = validCount,
            totalWindows = n,
            clippedOnFraction = clippedFrac,
        )

        return when {
            validCount < config.minValidWindows -> ActivePadResult(
                status = ActivePadStatus.INCONCLUSIVE_SATURATED,
                metrics = metrics,
                reason = "Слишком много окон перекрыто бликом ($validCount/$n пригодных)",
            )
            offMad > config.maxOffOffMad || onMad > config.maxOnOnMad -> ActivePadResult(
                status = ActivePadStatus.INCONCLUSIVE_MOTION,
                metrics = metrics,
                reason = "Сильное движение во время серии (offMad=${"%.1f".format(offMad)}, onMad=${"%.1f".format(onMad)})",
            )
            recErr > config.maxRecoveryError -> ActivePadResult(
                status = ActivePadStatus.INCONCLUSIVE_RECOVERY,
                metrics = metrics,
                reason = "Экспозиция не вернулась к базовому уровню (recErr=${"%.1f".format(recErr)})",
            )
            else -> ActivePadResult(
                status = ActivePadStatus.OBSERVED,
                metrics = metrics,
                reason = "Серия OFF-ON-OFF измерена корректно",
            )
        }
    }

    private fun releaseHardwareSafely() {
        if (torchActive) {
            runCatching { hardware.setTorch(false) }
            torchActive = false
        }
        if (aeLocked) {
            runCatching { hardware.setAeLock(false) }
            aeLocked = false
        }
    }

    private fun resetBuffers() {
        off1 = null
        off2 = null
        on1 = null
        on2 = null
        off3 = null
    }

    private fun median(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        val sorted = values.sorted()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[mid] else 0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fun formatActivePadSummary(result: ActivePadResult): String {
    val m = result.metrics ?: return "PAD: ${result.status.name} · ${result.reason}"
    val sign = if (m.torchDeltaLuma >= 0.0) "+" else ""
    return String.format(
        java.util.Locale.US,
        "PAD=%s · ΔL=%s%.1f · SNR=%.1f · off=%.1f · rec=%.1f · wins=%d/%d · %dms",
        result.status.name,
        sign,
        m.torchDeltaLuma,
        m.torchSnr,
        m.offOffMad,
        m.recoveryError,
        m.validWindows,
        m.totalWindows,
        m.durationMs,
    )
}
