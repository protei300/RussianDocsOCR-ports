package net.russiandocs.android.scanner

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class PadCorpusCollectorTest {

    @Test
    fun savesNativeJpegAndStrictMetaJsonAndCountsLabels() {
        val tmpDir = Files.createTempDirectory("pad_corpus_test").toFile()
        try {
            val f = LumaGridFrame(
                timestampMs = 100L,
                rows = 2,
                cols = 2,
                windowMean = doubleArrayOf(110.0, 112.5, 115.0, 111.0),
                windowClipped = booleanArrayOf(false, false, false, false),
                exposureTimeNs = 20_000_000L,
                iso = 250,
                flashFired = false,
            )
            val result = ActivePadResult(
                status = ActivePadStatus.OBSERVED,
                metrics = ActivePadMetrics(
                    durationMs = 740L,
                    offOffMad = 0.5,
                    onOnMad = 0.8,
                    recoveryError = 1.2,
                    torchDeltaLuma = 58.4,
                    torchSnr = 58.4,
                    validWindows = 34,
                    totalWindows = 36,
                    clippedOnFraction = 0.0556,
                    radianceRatio = 1.48,
                    symmetricRadianceRatio = 1.92,
                    postTorchRatio = 2.65,
                    recoveryRadianceRatio = 0.96,
                    gainRatioOnOff = 1.00,
                    exposureLocked = true,
                ),
                reason = "OK",
                burst = ActivePadBurstSnapshot(f, f, f, f, f),
            )
            val fakeJpeg = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0x01, 0x02, 0xFF.toByte(), 0xD9.toByte())

            val s1 = PadCorpusCollector.saveSample(
                rootDir = tmpDir,
                label = PadCorpusCollector.LABEL_GENUINE,
                jpegBytes = fakeJpeg,
                padResult = result,
                deviceManufacturer = "OnePlus",
                deviceModel = "CPH2573",
                androidSdk = 35,
                appVersion = "0.4.1-dev",
                nowMs = 1_766_260_000_000L,
            )
            assertEquals(1, s1.counts.genuine)
            assertEquals(0, s1.counts.screen)
            assertArrayEquals(fakeJpeg, File(s1.dir, "frame_orig.jpg").readBytes())
            val metaText = File(s1.dir, "meta.json").readText(Charsets.UTF_8)
            assertTrue(metaText.contains("\"schema\": \"rdocs_pad_sample_v1\""))
            assertTrue(metaText.contains("\"label\": \"genuine\""))
            assertTrue(metaText.contains("\"symmetric_radiance_ratio\": 1.9200"))
            assertTrue(metaText.contains("\"post_torch_ratio\": 2.6500"))
            assertTrue(metaText.contains("\"off1\":"))
            assertTrue(metaText.contains("\"off3\":"))

            val s2 = PadCorpusCollector.saveSample(
                rootDir = tmpDir,
                label = PadCorpusCollector.LABEL_SCREEN,
                jpegBytes = fakeJpeg,
                padResult = result,
                deviceManufacturer = "OnePlus",
                deviceModel = "CPH2573",
                androidSdk = 35,
                appVersion = "0.4.1-dev",
                nowMs = 1_766_260_005_000L,
            )
            assertEquals(1, s2.counts.genuine)
            assertEquals(1, s2.counts.screen)
            assertEquals(2, PadCorpusCollector.countSamples(tmpDir).total)
        } finally {
            tmpDir.deleteRecursively()
        }
    }
}
