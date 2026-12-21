package net.russiandocs.android.scanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer

class ActivePadCaptureTest {

    private class FakeHardware(override val hasFlashUnit: Boolean = true) : ActivePadHardware {
        var torchOn: Boolean = false
        var aeLocked: Boolean = false
        var torchTransitions: MutableList<Boolean> = mutableListOf()
        var failOnTorch: Boolean = false

        override fun setTorch(enabled: Boolean) {
            if (failOnTorch && enabled) throw IllegalStateException("Torch busy")
            torchOn = enabled
            torchTransitions += enabled
        }

        override fun setAeLock(locked: Boolean) {
            aeLocked = locked
        }
    }

    private fun makeFrame(
        ts: Long,
        baseLuma: Double,
        clippedIndices: Set<Int> = emptySet(),
        rows: Int = 6,
        cols: Int = 6,
    ): LumaGridFrame {
        val n = rows * cols
        val means = DoubleArray(n) { idx -> if (idx in clippedIndices) 252.0 else baseLuma }
        val clips = BooleanArray(n) { idx -> idx in clippedIndices }
        return LumaGridFrame(ts, rows, cols, means, clips)
    }

    @Test
    fun paperDocumentBurstMeasuresStrongDiffuseTorchResponseAndRestoresHardware() {
        val hw = FakeHardware()
        val sm = ActivePadStateMachine(hw)

        assertNull(sm.start(1000L))
        assertEquals(ActivePadState.BASELINE, sm.state)
        assertTrue(hw.aeLocked)
        assertFalse(hw.torchOn)

        // OFF1, OFF2 -> turns torch ON
        assertNull(sm.onFrame(makeFrame(1060L, 110.0)))
        assertNull(sm.onFrame(makeFrame(1120L, 111.0)))
        assertEquals(ActivePadState.TORCH_SETTLE, sm.state)
        assertTrue(hw.torchOn)

        // Transient frame during settle (< 350 ms without flashFired metadata) must be skipped
        assertNull(sm.onFrame(makeFrame(1220L, 145.0)))
        assertEquals(ActivePadState.TORCH_SETTLE, sm.state)

        // Settled ON1, ON2 with diffuse +42 luma rise and 4 specular-glare cover windows masked out
        val glareWins = setOf(14, 15, 20, 21)
        assertNull(sm.onFrame(makeFrame(1500L, 152.0, clippedIndices = glareWins)))
        assertEquals(ActivePadState.MEASURE_ON, sm.state)
        assertNull(sm.onFrame(makeFrame(1560L, 153.0, clippedIndices = glareWins)))
        assertEquals(ActivePadState.RECOVERY, sm.state)
        assertFalse(hw.torchOn)

        // Recovery OFF3 after >= 300 ms fallback settle (no flashFired metadata)
        val res = sm.onFrame(makeFrame(1880L, 111.5))
        assertNotNull(res)
        assertEquals(ActivePadStatus.OBSERVED, res!!.status)
        assertEquals(ActivePadVerdict.GENUINE_LIKELY, res.verdict)
        assertEquals(ActivePadState.DONE, sm.state)
        assertFalse(hw.torchOn)
        assertFalse(hw.aeLocked)
        assertEquals(listOf(true, false), hw.torchTransitions)

        val m = res.metrics!!
        assertEquals(32, m.validWindows)
        assertEquals(36, m.totalWindows)
        assertTrue("Expected diffuse torchDeltaLuma >= 40, got ${m.torchDeltaLuma}", m.torchDeltaLuma >= 40.0)
        assertTrue("Expected high torchSnr >= 20, got ${m.torchSnr}", m.torchSnr >= 20.0)
        assertTrue(m.offOffMad <= 2.0)
        assertTrue(m.recoveryError <= 2.0)
        assertTrue(m.durationMs <= 1500L)
        val summary = formatActivePadSummary(res)
        assertTrue(summary.startsWith("PAD=OBSERVED"))
        assertTrue(summary.contains("ΔL=+"))
        assertTrue(summary.contains("wins=32/36"))
    }

    @Test
    fun selfEmissiveScreenShowsNearZeroDiffuseDeltaUnderSameStableBurst() {
        val hw = FakeHardware()
        val sm = ActivePadStateMachine(hw)
        assertNull(sm.start(0L))
        assertNull(sm.onFrame(makeFrame(50L, 140.0)))
        assertNull(sm.onFrame(makeFrame(100L, 140.5)))
        assertNull(sm.onFrame(makeFrame(480L, 142.0))) // ON1: self-emissive display barely rises
        assertNull(sm.onFrame(makeFrame(540L, 142.0))) // ON2
        val res = sm.onFrame(makeFrame(880L, 140.5))!!
        assertEquals(ActivePadStatus.OBSERVED, res.status)
        assertEquals(ActivePadVerdict.SCREEN_SUSPECT, res.verdict)
        assertTrue(res.metrics!!.torchDeltaLuma < 3.0)
    }

    @Test
    fun gatesNoTorchMotionSaturationRecoveryAndHard1500MsTimeoutSafely() {
        // 1. No torch -> immediate NOT_APPLICABLE_NO_TORCH without touching hardware
        val noFlash = FakeHardware(hasFlashUnit = false)
        val smNoFlash = ActivePadStateMachine(noFlash)
        val rNoFlash = smNoFlash.start(0L)!!
        assertEquals(ActivePadStatus.NOT_APPLICABLE_NO_TORCH, rNoFlash.status)
        assertFalse(noFlash.torchOn)
        assertFalse(noFlash.aeLocked)

        // 2. Strong hand motion between OFF1 and OFF2 -> INCONCLUSIVE_MOTION
        val hwMot = FakeHardware()
        val smMot = ActivePadStateMachine(hwMot)
        smMot.start(0L)
        smMot.onFrame(makeFrame(50L, 100.0))
        smMot.onFrame(makeFrame(100L, 125.0)) // 25 luma jump!
        smMot.onFrame(makeFrame(480L, 160.0))
        smMot.onFrame(makeFrame(540L, 161.0))
        val rMot = smMot.onFrame(makeFrame(880L, 101.0))!!
        assertEquals(ActivePadStatus.INCONCLUSIVE_MOTION, rMot.status)
        assertFalse(hwMot.torchOn)
        assertFalse(hwMot.aeLocked)

        // 3. Blanket specular glare covering >24/36 windows -> INCONCLUSIVE_SATURATED
        val hwSat = FakeHardware()
        val smSat = ActivePadStateMachine(hwSat)
        smSat.start(0L)
        smSat.onFrame(makeFrame(50L, 110.0))
        smSat.onFrame(makeFrame(100L, 110.5))
        val heavyGlare = (0 until 30).toSet()
        smSat.onFrame(makeFrame(480L, 150.0, clippedIndices = heavyGlare))
        smSat.onFrame(makeFrame(540L, 150.0, clippedIndices = heavyGlare))
        val rSat = smSat.onFrame(makeFrame(880L, 110.0))!!
        assertEquals(ActivePadStatus.INCONCLUSIVE_SATURATED, rSat.status)

        // 4. Hard timeout while torch is ON must unconditionally turn torch OFF and unlock AE
        val hwTo = FakeHardware()
        val smTo = ActivePadStateMachine(hwTo)
        smTo.start(1000L)
        smTo.onFrame(makeFrame(1050L, 110.0))
        smTo.onFrame(makeFrame(1100L, 110.0))
        assertTrue(hwTo.torchOn)
        val rTo = smTo.onFrame(makeFrame(2901L, 150.0))!!
        assertEquals(ActivePadStatus.INCONCLUSIVE_TIMEOUT, rTo.status)
        assertFalse(hwTo.torchOn)
        assertFalse(hwTo.aeLocked)

        // 5. Cancel mid-burst must also turn torch OFF and unlock AE
        val hwCancel = FakeHardware()
        val smCancel = ActivePadStateMachine(hwCancel)
        smCancel.start(0L)
        smCancel.onFrame(makeFrame(50L, 110.0))
        smCancel.onFrame(makeFrame(100L, 110.0))
        assertTrue(hwCancel.torchOn)
        val rCancel = smCancel.cancel()
        assertEquals(ActivePadStatus.CANCELLED, rCancel.status)
        assertFalse(hwCancel.torchOn)
        assertFalse(hwCancel.aeLocked)
    }

    @Test
    fun yPlaneSamplerComputesWindowMeansAndSpecularClipMask() {
        val w = 120
        val h = 120
        val buf = ByteBuffer.allocate(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                // Top-left inner quadrant blown out to 252, rest at 100
                val v = if (x < 60 && y < 60) 252 else 100
                buf.put(v.toByte())
            }
        }
        buf.flip()
        val grid = ActivePadSampler.sampleLumaGrid(buf, w, h, w, 1, timestampMs = 42L, rows = 4, cols = 4)
        assertEquals(16, grid.windowCount)
        assertTrue(grid.windowClipped[0]) // top-left inner window is saturated
        assertEquals(252.0, grid.windowMean[0], 1e-3)
        assertFalse(grid.windowClipped[15]) // bottom-right inner window is clean 100
        assertEquals(100.0, grid.windowMean[15], 1e-3)
    }

    @Test
    fun exposureNormalizedRadianceRecoversPaperResponseEvenWhenOemResetsAeLock() {
        // Reproduces real OnePlus CPH2573 finding:
        // On reflective paper, OEM AE slashed exposure 3.8x during torch ON so raw deltaLuma was -4.8
        // and raw OFF3 dropped by 87.7, yet true physical scene radiance rose ~3.6x and recovered to 1.00x!
        fun frameWithExp(ts: Long, luma: Double, expMs: Long, iso: Int): LumaGridFrame {
            val n = 36
            return LumaGridFrame(
                timestampMs = ts,
                rows = 6,
                cols = 6,
                windowMean = DoubleArray(n) { luma },
                windowClipped = BooleanArray(n) { false },
                exposureTimeNs = expMs * 1_000_000L,
                iso = iso,
            )
        }

        val hwPaper = FakeHardware()
        val smPaper = ActivePadStateMachine(hwPaper)
        smPaper.start(0L)
        smPaper.onFrame(frameWithExp(50L, 120.0, expMs = 30L, iso = 400))  // gain=12000, rad=0.010
        smPaper.onFrame(frameWithExp(100L, 120.2, expMs = 30L, iso = 400))
        // OEM slashed exposure to 10ms, ISO 300 (gain=3000 -> 4x lower gain) while luma stayed 115
        smPaper.onFrame(frameWithExp(480L, 115.2, expMs = 10L, iso = 300)) // rad=0.0384 -> 3.84x!
        smPaper.onFrame(frameWithExp(540L, 115.2, expMs = 10L, iso = 300))
        // OFF3 right after torch off still has lowered exposure (gain=3000) -> raw luma drops to 30,
        // but normalized radiance 30 / 3000 = 0.010 matches OFF1 exactly (recovery=1.00x)!
        val resPaper = smPaper.onFrame(frameWithExp(880L, 30.0, expMs = 10L, iso = 300))!!
        assertEquals(ActivePadStatus.OBSERVED, resPaper.status)
        val mp = resPaper.metrics!!
        assertTrue("Expected radianceRatio >= 3.5x on paper, got ${mp.radianceRatio}", (mp.radianceRatio ?: 0.0) >= 3.5)
        assertEquals(1.0, mp.recoveryRadianceRatio ?: 0.0, 0.05)
        assertTrue(formatActivePadSummary(resPaper).contains("sym=3.8"))

        // Contrast with self-emissive screen where AE barely changes (gain 12000 -> 10800 -> 10800)
        val hwScreen = FakeHardware()
        val smScreen = ActivePadStateMachine(hwScreen)
        smScreen.start(0L)
        smScreen.onFrame(frameWithExp(50L, 140.0, expMs = 30L, iso = 400))
        smScreen.onFrame(frameWithExp(100L, 140.5, expMs = 30L, iso = 400))
        smScreen.onFrame(frameWithExp(480L, 140.2, expMs = 27L, iso = 400)) // gain 0.9x, rad 1.11x
        smScreen.onFrame(frameWithExp(540L, 140.2, expMs = 27L, iso = 400))
        val resScreen = smScreen.onFrame(frameWithExp(880L, 126.0, expMs = 27L, iso = 400))!!
        assertEquals(ActivePadStatus.OBSERVED, resScreen.status)
        val ms = resScreen.metrics!!
        assertTrue("Expected low radianceRatio <= 1.25x on screen, got ${ms.radianceRatio}", (ms.radianceRatio ?: 9.0) <= 1.25)
    }

    @Test
    fun waitsForActualCamera2FlashFiredBeforeMeasuringOnAndFlashOffBeforeRecovery() {
        val hw = FakeHardware()
        val sm = ActivePadStateMachine(hw)
        fun f(ts: Long, luma: Double, fired: Boolean) = LumaGridFrame(
            timestampMs = ts,
            rows = 6,
            cols = 6,
            windowMean = DoubleArray(36) { luma },
            windowClipped = BooleanArray(36) { false },
            exposureTimeNs = 20_000_000L,
            iso = 200,
            flashFired = fired,
        )

        sm.start(0L)
        sm.onFrame(f(40L, 100.0, fired = false)) // OFF1
        sm.onFrame(f(80L, 100.5, fired = false)) // OFF2 -> torch requested
        assertEquals(ActivePadState.TORCH_SETTLE, sm.state)

        // Slow LED ramp: at +220 ms flashFired is STILL false -> must NOT enter MEASURE_ON!
        assertNull(sm.onFrame(f(300L, 100.0, fired = false)))
        assertEquals(ActivePadState.TORCH_SETTLE, sm.state)

        // At +280 ms LED actually fires -> enters MEASURE_ON and captures ON1, ON2
        assertNull(sm.onFrame(f(360L, 185.0, fired = true)))
        assertEquals(ActivePadState.MEASURE_ON, sm.state)
        assertNull(sm.onFrame(f(400L, 186.0, fired = true)))
        assertEquals(ActivePadState.RECOVERY, sm.state)

        // Slow LED shutoff: at +80 ms flashFired is STILL true -> must NOT capture OFF3 yet!
        assertNull(sm.onFrame(f(480L, 184.0, fired = true)))
        assertEquals(ActivePadState.RECOVERY, sm.state)

        // LTM settling after flash off: first off-frame at 530ms still drifting (60 -> 85 -> 100 -> 100.5)
        assertNull(sm.onFrame(f(530L, 60.0, fired = false)))
        assertNull(sm.onFrame(f(570L, 85.0, fired = false)))
        assertNull(sm.onFrame(f(610L, 100.0, fired = false)))
        val res = sm.onFrame(f(650L, 100.5, fired = false))!!
        assertEquals(ActivePadStatus.OBSERVED, res.status)
        val m = res.metrics!!
        assertTrue((m.radianceRatio ?: 0.0) >= 1.8)
        assertTrue((m.symmetricRadianceRatio ?: 0.0) >= 1.8)
        assertTrue((m.postTorchRatio ?: 0.0) >= 1.8)
        assertEquals(1.0, m.recoveryRadianceRatio ?: 0.0, 0.05)
        assertNotNull(res.burst)
        assertEquals(ActivePadVerdict.GENUINE_LIKELY, res.verdict)
    }

    @Test
    fun acceptsSettledOemLtmShiftInOff3AndRejectsUnsettledOrCollapsedRecovery() {
        fun f(ts: Long, luma: Double, fired: Boolean) = LumaGridFrame(
            timestampMs = ts,
            rows = 6,
            cols = 6,
            windowMean = DoubleArray(36) { luma },
            windowClipped = BooleanArray(36) { false },
            exposureTimeNs = 20_000_000L,
            iso = 200,
            flashFired = fired,
        )

        // 1. Positive control (real OnePlus CPH2573 screen LTM shift: OFF=160 -> ON=110 -> OFF3 settled at 96)
        // recRad = 96/160 = 0.60x (< 0.70x old cutoff), but exposure is locked and OFF3 settled cleanly (mad=0.3),
        // giving postTorchRatio = 110/96 = 1.146x and sym = 110/128 = 0.859x -> OBSERVED + SCREEN_SUSPECT.
        val smScreen = ActivePadStateMachine(FakeHardware())
        smScreen.start(0L)
        smScreen.onFrame(f(40L, 160.0, fired = false))
        smScreen.onFrame(f(80L, 160.2, fired = false))
        smScreen.onFrame(f(220L, 110.0, fired = true))
        smScreen.onFrame(f(260L, 110.2, fired = true))
        assertNull(smScreen.onFrame(f(360L, 96.3, fired = false))) // < 120 ms min settle
        val rScreen = smScreen.onFrame(f(400L, 96.0, fired = false))!!
        assertEquals(ActivePadStatus.OBSERVED, rScreen.status)
        assertEquals(ActivePadVerdict.SCREEN_SUSPECT, rScreen.verdict)
        assertTrue((rScreen.metrics!!.off3SettleMad ?: 99.0) <= 1.0)
        assertEquals(0.60, rScreen.metrics!!.recoveryRadianceRatio ?: 0.0, 0.02)

        // 2. Positive control (real OnePlus CPH2573 paper LTM shift: OFF=140 -> ON=160 -> OFF3 settled at 88)
        // recRad = 0.63x, postTorchRatio = 160/88 = 1.82x, sym = 160/114 = 1.40x -> OBSERVED + GENUINE_LIKELY.
        val smPaper = ActivePadStateMachine(FakeHardware())
        smPaper.start(0L)
        smPaper.onFrame(f(40L, 140.0, fired = false))
        smPaper.onFrame(f(80L, 140.3, fired = false))
        smPaper.onFrame(f(220L, 160.0, fired = true))
        smPaper.onFrame(f(260L, 160.2, fired = true))
        assertNull(smPaper.onFrame(f(360L, 88.2, fired = false)))
        val rPaper = smPaper.onFrame(f(400L, 88.0, fired = false))!!
        assertEquals(ActivePadStatus.OBSERVED, rPaper.status)
        assertEquals(ActivePadVerdict.GENUINE_LIKELY, rPaper.verdict)

        // 3. Negative control A: OFF3 still wildly drifting at recoverySettleMaxMs (stepMad=18.0 > 4.0)
        // -> must stay INCONCLUSIVE_RECOVERY + INCONCLUSIVE!
        val smDrift = ActivePadStateMachine(FakeHardware())
        smDrift.start(0L)
        smDrift.onFrame(f(40L, 160.0, fired = false))
        smDrift.onFrame(f(80L, 160.0, fired = false))
        smDrift.onFrame(f(220L, 110.0, fired = true))
        smDrift.onFrame(f(260L, 110.0, fired = true))
        assertNull(smDrift.onFrame(f(400L, 120.0, fired = false)))
        assertNull(smDrift.onFrame(f(520L, 78.0, fired = false)))
        val rDrift = smDrift.onFrame(f(690L, 96.0, fired = false))!! // >= 420 ms max, stepMad=18
        assertEquals(ActivePadStatus.INCONCLUSIVE_RECOVERY, rDrift.status)
        assertEquals(ActivePadVerdict.INCONCLUSIVE, rDrift.verdict)

        // 4. Negative control B: extreme collapse (recRad=0.25x < 0.45, e.g. lens occluded)
        // even if settled -> must stay INCONCLUSIVE_RECOVERY + INCONCLUSIVE!
        val smOccluded = ActivePadStateMachine(FakeHardware())
        smOccluded.start(0L)
        smOccluded.onFrame(f(40L, 160.0, fired = false))
        smOccluded.onFrame(f(80L, 160.0, fired = false))
        smOccluded.onFrame(f(220L, 110.0, fired = true))
        smOccluded.onFrame(f(260L, 110.0, fired = true))
        assertNull(smOccluded.onFrame(f(360L, 40.2, fired = false)))
        val rOcc = smOccluded.onFrame(f(400L, 40.0, fired = false))!!
        assertEquals(ActivePadStatus.INCONCLUSIVE_RECOVERY, rOcc.status)
        assertEquals(ActivePadVerdict.INCONCLUSIVE, rOcc.verdict)
    }
}
