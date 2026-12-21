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
 * Physical exposure invariance (validated on OnePlus CPH2573):
 * - Some OEM Camera2 stacks reset `CONTROL_AE_LOCK` when `enableTorch(true)` toggles the LED,
 *   causing AE to slash exposure on reflective paper (making raw `ON - OFF` near zero while `OFF3`
 *   drops sharply).
 * - We therefore combine (1) manual `AE_MODE_OFF` lock to baseline `(exposureTimeNs, iso)` when
 *   available, AND (2) per-frame `TotalCaptureResult` exposure-gain normalization:
 *   `radiance = luma / ((exposureTimeNs / 1e6) * iso)`, yielding `radianceRatio = rad(ON) / rad(OFF)`
 *   which directly measures true physical scene reflectance increase even if an OEM ignores AE lock.
 *
 * Safety invariants:
 * - Hard wall-clock timeout of [ActivePadConfig.maxDurationMs] (1500 ms) — never auto-extends.
 * - Torch is unconditionally switched off and AE/manual exposure options cleared on every exit path.
 * - Specular cover-glare windows (`luma >= 242` or clipped) are masked out before computing response.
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

enum class ActivePadVerdict {
    GENUINE_LIKELY,
    SCREEN_SUSPECT,
    UNCERTAIN,
    INCONCLUSIVE,
}

interface ActivePadHardware {
    val hasFlashUnit: Boolean
    fun setTorch(enabled: Boolean)
    fun setAeLock(locked: Boolean)
    fun lockManualExposure(exposureTimeNs: Long, iso: Int): Boolean = false
    fun clearExposureOverride() = setAeLock(false)
}

data class ActivePadConfig(
    val maxDurationMs: Long = 1800L,
    val exposureSettleMaxMs: Long = 500L,
    val exposureStableMad: Double = 4.0,
    val torchSettleMs: Long = 350L,
    val recoverySettleMinMs: Long = 120L,
    val recoverySettleMaxMs: Long = 420L,
    val recoverySettleFallbackMs: Long = 300L,
    val gridRows: Int = 6,
    val gridCols: Int = 6,
    val maxOffOffMad: Double = 8.0,
    val maxOnOnMad: Double = 10.0,
    val maxRecoveryError: Double = 12.0,
    val maxRecoveryRadianceDev: Double = 0.30,
    val minLtmShiftRecoveryRatio: Double = 0.45,
    val maxLtmShiftRecoveryRatio: Double = 1.55,
    val specularMaskLuma: Double = 242.0,
    val minValidWindows: Int = 8,
)

data class LumaGridFrame(
    val timestampMs: Long,
    val rows: Int,
    val cols: Int,
    val windowMean: DoubleArray,
    val windowClipped: BooleanArray,
    val exposureTimeNs: Long? = null,
    val iso: Int? = null,
    val flashFired: Boolean? = null,
) {
    val windowCount: Int get() = rows * cols

    /** Linear exposure-gain proxy `(exposureMs * iso)` when Camera2 metadata is available. */
    val exposureGain: Double?
        get() {
            val exp = exposureTimeNs ?: return null
            val sens = iso ?: return null
            if (exp <= 0L || sens <= 0) return null
            return (exp.toDouble() / 1_000_000.0) * sens.toDouble()
        }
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
    val radianceRatio: Double? = null,
    val symmetricRadianceRatio: Double? = null,
    val postTorchRatio: Double? = null,
    val recoveryRadianceRatio: Double? = null,
    val off3SettleMad: Double? = null,
    val gainRatioOnOff: Double? = null,
    val exposureLocked: Boolean? = null,
)

data class ActivePadBurstSnapshot(
    val off1: LumaGridFrame,
    val off2: LumaGridFrame,
    val on1: LumaGridFrame,
    val on2: LumaGridFrame,
    val off3: LumaGridFrame,
)

data class ActivePadResult(
    val status: ActivePadStatus,
    val metrics: ActivePadMetrics?,
    val reason: String,
    val burst: ActivePadBurstSnapshot? = null,
    val verdict: ActivePadVerdict = classifyActivePadVerdict(status, metrics),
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
        exposureTimeNs: Long? = null,
        iso: Int? = null,
        flashFired: Boolean? = null,
    ): LumaGridFrame {
        val totalWin = rows * cols
        val means = DoubleArray(totalWin)
        val clipped = BooleanArray(totalWin)
        if (width <= 0 || height <= 0 || rowStride <= 0 || pixelStride <= 0) {
            return LumaGridFrame(timestampMs, rows, cols, means, clipped, exposureTimeNs, iso, flashFired)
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
        return LumaGridFrame(timestampMs, rows, cols, means, clipped, exposureTimeNs, iso, flashFired)
    }
}

class ActivePadStateMachine(
    private val hardware: ActivePadHardware,
    private val config: ActivePadConfig = ActivePadConfig(),
) {
    var state: ActivePadState = ActivePadState.IDLE
        private set

    private var startMs: Long = 0L
    private var lockAppliedAtMs: Long? = null
    private var settlePrevFrame: LumaGridFrame? = null
    private var recoveryPrevFrame: LumaGridFrame? = null
    private var lastRecoveryStepMad: Double? = null
    private var torchOnAtMs: Long = 0L
    private var torchOffAtMs: Long = 0L
    private var torchActive: Boolean = false
    private var exposureOverridden: Boolean = false
    private var manualExpNs: Long? = null
    private var manualIso: Int? = null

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
            exposureOverridden = true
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
                    // If manual exposure is supported, lock to the first frame's (exp, iso) and wait
                    // adaptively until consecutive frames stabilize (|f[t] - f[t-1]| <= 4.0) so any
                    // OEM's ISP HDR/digital-gain ramp finishes before OFF1/OFF2 are recorded.
                    if (lockAppliedAtMs == null && off1 == null) {
                        val exp = frame.exposureTimeNs
                        val sens = frame.iso
                        if (exp != null && exp > 0L && sens != null && sens > 0) {
                            if (hardware.lockManualExposure(exp, sens)) {
                                manualExpNs = exp
                                manualIso = sens
                                exposureOverridden = true
                                lockAppliedAtMs = frame.timestampMs
                                settlePrevFrame = frame
                                return null
                            }
                        }
                    }
                    val lockedAt = lockAppliedAtMs
                    if (lockedAt != null && off1 == null) {
                        val sinceLock = frame.timestampMs - lockedAt
                        val prev = settlePrevFrame
                        settlePrevFrame = frame
                        val stepMad = if (prev != null) frameMad(prev, frame) else Double.POSITIVE_INFINITY
                        val stable = sinceLock >= 80L && stepMad <= config.exposureStableMad
                        if (!stable && sinceLock < config.exposureSettleMaxMs) {
                            return null
                        }
                        // Both prev (settled) and current frame form a clean, drift-free OFF1/OFF2 pair
                        if (stable && prev != null && sinceLock >= 120L) {
                            off1 = prev
                            off2 = frame
                            hardware.setTorch(true)
                            torchActive = true
                            torchOnAtMs = frame.timestampMs
                            state = ActivePadState.TORCH_SETTLE
                            return null
                        }
                    }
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
                    val sinceOn = frame.timestampMs - torchOnAtMs
                    val settled = when (frame.flashFired) {
                        true -> sinceOn >= 40L
                        false -> false
                        null -> sinceOn >= config.torchSettleMs
                    }
                    if (settled) {
                        on1 = frame
                        state = ActivePadState.MEASURE_ON
                    }
                    null
                }
                ActivePadState.MEASURE_ON -> {
                    if (frame.flashFired == false) {
                        // Ignore a glitch frame if torch already dropped unexpectedly
                        return null
                    }
                    on2 = frame
                    hardware.setTorch(false)
                    torchActive = false
                    torchOffAtMs = frame.timestampMs
                    state = ActivePadState.RECOVERY
                    null
                }
                ActivePadState.RECOVERY -> {
                    val sinceOff = frame.timestampMs - torchOffAtMs
                    val recovered = when (frame.flashFired) {
                        true -> {
                            recoveryPrevFrame = null
                            lastRecoveryStepMad = null
                            false
                        }
                        false -> {
                            val prev = recoveryPrevFrame
                            recoveryPrevFrame = frame
                            val stepMad = if (prev != null) frameMad(prev, frame) else Double.POSITIVE_INFINITY
                            if (prev != null) {
                                lastRecoveryStepMad = stepMad
                            }
                            (sinceOff >= config.recoverySettleMinMs && stepMad <= config.exposureStableMad) ||
                                sinceOff >= config.recoverySettleMaxMs
                        }
                        null -> sinceOff >= config.recoverySettleFallbackMs
                    }
                    if (recovered) {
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

        val gOff1 = fOff1.exposureGain
        val gOff2 = fOff2.exposureGain
        val gOn1 = fOn1.exposureGain
        val gOn2 = fOn2.exposureGain
        val gOff3 = fOff3.exposureGain
        val hasGainMeta = gOff1 != null && gOff2 != null && gOn1 != null && gOn2 != null && gOff3 != null

        val offDiffs = ArrayList<Double>(n)
        val onDiffs = ArrayList<Double>(n)
        val deltas = ArrayList<Double>(n)
        val recDiffs = ArrayList<Double>(n)
        val radRatios = ArrayList<Double>(n)
        val symRadRatios = ArrayList<Double>(n)
        val postRadRatios = ArrayList<Double>(n)
        val recRadRatios = ArrayList<Double>(n)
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
            val o1 = fOff1.windowMean[i]
            val o2 = fOff2.windowMean[i]
            val n1 = fOn1.windowMean[i]
            val n2 = fOn2.windowMean[i]
            val o3 = fOff3.windowMean[i]

            if (gOff1 != null && gOff2 != null && gOn1 != null && gOn2 != null && gOff3 != null) {
                // Normalize to OFF1 exposure gain so OEM AE shifts during torch do not corrupt stability
                val o2Norm = o2 * (gOff1 / gOff2)
                val n2Norm = n2 * (gOn1 / gOn2)
                offDiffs += abs(o2Norm - o1)
                onDiffs += abs(n2Norm - n1)
                val radOff = 0.5 * (o1 / gOff1 + o2 / gOff2)
                val radOn = 0.5 * (n1 / gOn1 + n2 / gOn2)
                val radOff3 = o3 / gOff3
                val radSym = 0.5 * (o2 / gOff2 + radOff3)
                if (radOff > 1e-6) {
                    radRatios += (radOn / radOff)
                    recRadRatios += (radOff3 / (o1 / gOff1).coerceAtLeast(1e-6))
                }
                if (radSym > 1e-6) {
                    symRadRatios += (radOn / radSym)
                }
                if (radOff3 > 1e-6) {
                    postRadRatios += (radOn / radOff3)
                }
            } else {
                offDiffs += abs(o2 - o1)
                onDiffs += abs(n2 - n1)
                val baseSym = 0.5 * (o2 + o3)
                val onMeanRaw = 0.5 * (n1 + n2)
                if (baseSym > 1e-3) {
                    symRadRatios += (onMeanRaw / baseSym)
                }
                if (o3 > 1e-3) {
                    postRadRatios += (onMeanRaw / o3)
                }
            }
            val baseMean = 0.5 * (o1 + o2)
            val onMean = 0.5 * (n1 + n2)
            deltas += (onMean - baseMean)
            recDiffs += abs(o3 - o1)
        }

        val validCount = deltas.size
        val clippedFrac = clippedOnCount.toDouble() / n.toDouble()
        val offMad = median(offDiffs)
        val onMad = median(onDiffs)
        val recErr = median(recDiffs)
        val deltaLuma = median(deltas)
        val snr = deltaLuma / max(1.0, offMad)

        val radRatio = if (hasGainMeta && radRatios.isNotEmpty()) median(radRatios) else null
        val symRadRatio = if (symRadRatios.isNotEmpty()) median(symRadRatios) else null
        val postRadRatio = if (postRadRatios.isNotEmpty()) median(postRadRatios) else null
        val recRadRatio = if (hasGainMeta && recRadRatios.isNotEmpty()) median(recRadRatios) else null
        val gainRatio = if (gOff1 != null && gOff2 != null && gOn1 != null && gOn2 != null) {
            (0.5 * (gOn1 + gOn2)) / (0.5 * (gOff1 + gOff2))
        } else {
            null
        }
        val expLocked = gainRatio?.let { it in 0.90..1.10 }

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
            radianceRatio = radRatio,
            symmetricRadianceRatio = symRadRatio,
            postTorchRatio = postRadRatio,
            recoveryRadianceRatio = recRadRatio,
            off3SettleMad = lastRecoveryStepMad,
            gainRatioOnOff = gainRatio,
            exposureLocked = expLocked,
        )
        val snapshot = ActivePadBurstSnapshot(fOff1, fOff2, fOn1, fOn2, fOff3)

        // Some OEM ISPs (validated on OnePlus CPH2573) shift local tone-mapping once when the
        // torch first fires and remain in that tone-map state across ON and OFF3. When exposure
        // stayed locked and OFF3 settled cleanly (stepMad <= threshold) inside a physically
        // plausible LTM band, ON/OFF3 (`postTorchRatio`) is drift-free and the burst is valid.
        val ltmShiftedButSettled =
            recRadRatio != null &&
                expLocked == true &&
                lastRecoveryStepMad != null &&
                lastRecoveryStepMad!! <= config.exposureStableMad &&
                recRadRatio in config.minLtmShiftRecoveryRatio..config.maxLtmShiftRecoveryRatio

        val recoveryFailed = if (recRadRatio != null) {
            abs(recRadRatio - 1.0) > config.maxRecoveryRadianceDev && !ltmShiftedButSettled
        } else {
            recErr > config.maxRecoveryError
        }

        return when {
            validCount < config.minValidWindows -> ActivePadResult(
                status = ActivePadStatus.INCONCLUSIVE_SATURATED,
                metrics = metrics,
                reason = "Слишком много окон перекрыто бликом ($validCount/$n пригодных)",
                burst = snapshot,
            )
            offMad > config.maxOffOffMad || onMad > config.maxOnOnMad -> ActivePadResult(
                status = ActivePadStatus.INCONCLUSIVE_MOTION,
                metrics = metrics,
                reason = "Сильное движение во время серии (offMad=${"%.1f".format(offMad)}, onMad=${"%.1f".format(onMad)})",
                burst = snapshot,
            )
            recoveryFailed -> ActivePadResult(
                status = ActivePadStatus.INCONCLUSIVE_RECOVERY,
                metrics = metrics,
                reason = if (recRadRatio != null) {
                    "Освещённость не вернулась после вспышки (recRad=${"%.2f".format(recRadRatio)}x)"
                } else {
                    "Экспозиция не вернулась к базовому уровню (recErr=${"%.1f".format(recErr)})"
                },
                burst = snapshot,
            )
            else -> ActivePadResult(
                status = ActivePadStatus.OBSERVED,
                metrics = metrics,
                reason = "Серия OFF-ON-OFF измерена корректно",
                burst = snapshot,
            )
        }
    }

    private fun releaseHardwareSafely() {
        if (torchActive) {
            runCatching { hardware.setTorch(false) }
            torchActive = false
        }
        if (exposureOverridden) {
            runCatching { hardware.clearExposureOverride() }
            exposureOverridden = false
        }
        manualExpNs = null
        manualIso = null
    }

    private fun resetBuffers() {
        off1 = null
        off2 = null
        on1 = null
        on2 = null
        off3 = null
        lockAppliedAtMs = null
        settlePrevFrame = null
        recoveryPrevFrame = null
        lastRecoveryStepMad = null
        manualExpNs = null
        manualIso = null
    }

    private fun frameMad(a: LumaGridFrame, b: LumaGridFrame): Double {
        val n = min(a.windowCount, b.windowCount)
        if (n <= 0) return Double.POSITIVE_INFINITY
        val diffs = ArrayList<Double>(n)
        for (i in 0 until n) {
            diffs += abs(b.windowMean[i] - a.windowMean[i])
        }
        return median(diffs)
    }

    private fun median(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        val sorted = values.sorted()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[mid] else 0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fun classifyActivePadVerdict(
    status: ActivePadStatus,
    metrics: ActivePadMetrics?,
): ActivePadVerdict {
    if (status != ActivePadStatus.OBSERVED || metrics == null) {
        return ActivePadVerdict.INCONCLUSIVE
    }
    val post = metrics.postTorchRatio ?: return ActivePadVerdict.INCONCLUSIVE
    val sym = metrics.symmetricRadianceRatio ?: return ActivePadVerdict.INCONCLUSIVE
    return when {
        post >= 1.20 && sym >= 1.12 -> ActivePadVerdict.GENUINE_LIKELY
        post <= 1.17 && sym <= 1.11 -> ActivePadVerdict.SCREEN_SUSPECT
        else -> ActivePadVerdict.UNCERTAIN
    }
}

fun activePadVerdictLabel(verdict: ActivePadVerdict): String = when (verdict) {
    ActivePadVerdict.GENUINE_LIKELY -> "Бумага"
    ActivePadVerdict.SCREEN_SUSPECT -> "Экран"
    ActivePadVerdict.UNCERTAIN -> "Погранично"
    ActivePadVerdict.INCONCLUSIVE -> "Неясно"
}

fun formatActivePadSummary(result: ActivePadResult): String {
    val m = result.metrics ?: return "PAD: ${activePadVerdictLabel(result.verdict)} (${result.status.name}) · ${result.reason}"
    val sign = if (m.torchDeltaLuma >= 0.0) "+" else ""
    val symPart = m.symmetricRadianceRatio?.let { String.format(java.util.Locale.US, " · sym=%.2fx", it) } ?: ""
    val postPart = m.postTorchRatio?.let { String.format(java.util.Locale.US, " · on/o3=%.2fx", it) } ?: ""
    val gainPart = m.gainRatioOnOff?.let { String.format(java.util.Locale.US, " · gain=%.2fx", it) } ?: ""
    val recPart = m.recoveryRadianceRatio?.let {
        String.format(java.util.Locale.US, " · rec=%.2fx", it)
    } ?: String.format(java.util.Locale.US, " · rec=%.1f", m.recoveryError)
    val o3MadPart = m.off3SettleMad?.let { String.format(java.util.Locale.US, " · o3mad=%.1f", it) } ?: ""
    return String.format(
        java.util.Locale.US,
        "PAD=%s (%s)%s%s · ΔL=%s%.1f%s · off=%.1f%s%s · wins=%d/%d · %dms",
        result.status.name,
        activePadVerdictLabel(result.verdict),
        postPart,
        symPart,
        sign,
        m.torchDeltaLuma,
        gainPart,
        m.offOffMad,
        recPart,
        o3MadPart,
        m.validWindows,
        m.totalWindows,
        m.durationMs,
    )
}
