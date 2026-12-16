package net.russiandocs.android.engine

import android.content.Context
import android.content.res.AssetManager
import android.os.Debug
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

public enum class XnnpackMode {
    OFF,
    DETECTORS_ONLY,
    ALL,
}

public enum class SessionPolicy {
    /** Load all base-profile sessions up front on Recognizer construction. */
    EAGER_BASE,

    /** Create each session on first use and keep it pinned in memory. */
    LAZY_PINNED,

    /** Create heavy detector sessions on demand and close them right after their stage finishes. */
    STAGED,
}

public data class SessionCreateMetric(
    val modelKey: String,
    val source: String,
    val createMs: Double,
    val xnnpack: Boolean,
)

public object AndroidRuntimeConfig {
    @Volatile
    public var assetManager: AssetManager? = null

    @Volatile
    public var modelsRoot: String = ""

    @Volatile
    public var useMmap: Boolean = true

    @Volatile
    public var xnnpackMode: XnnpackMode = XnnpackMode.OFF

    @Volatile
    public var disableCpuMemArena: Boolean = false

    @Volatile
    public var assetPrefix: String = "rdocs"

    public val sessionsCreated: AtomicInteger = AtomicInteger(0)
    public val createMetrics: MutableList<SessionCreateMetric> = java.util.Collections.synchronizedList(ArrayList())
    public val firstRunMs: ConcurrentHashMap<String, Double> = ConcurrentHashMap()

    public fun resetMetrics() {
        sessionsCreated.set(0)
        createMetrics.clear()
        firstRunMs.clear()
    }

    /** Maps a local `modelsRoot/...` file path back to its relative path inside APK assets. */
    public fun toAssetPath(localPath: String): String? {
        val root = modelsRoot
        if (root.isEmpty()) return null
        val normLocal = localPath.replace('\\', '/')
        val normRoot = root.replace('\\', '/').trimEnd('/')
        if (!normLocal.startsWith("$normRoot/")) return null
        val rel = normLocal.removePrefix("$normRoot/")
        return "$assetPrefix/$rel"
    }
}

public data class MemorySnapshot(
    val totalPssMb: Double,
    val nativePssMb: Double,
    val dalvikPssMb: Double,
    val nativeHeapMb: Double,
    val javaHeapMb: Double,
) {
    public companion object {
        public fun capture(): MemorySnapshot {
            val mi = Debug.MemoryInfo()
            Debug.getMemoryInfo(mi)
            val rt = Runtime.getRuntime()
            val javaUsed = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
            val nativeUsed = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)
            return MemorySnapshot(
                totalPssMb = mi.totalPss / 1024.0,
                nativePssMb = mi.nativePss / 1024.0,
                dalvikPssMb = mi.dalvikPss / 1024.0,
                nativeHeapMb = nativeUsed,
                javaHeapMb = javaUsed,
            )
        }
    }
}

/**
 * Prepares the local `filesDir/rdocs` metadata tree from APK assets.
 *
 * When [useMmap] is true:
 * - Small metadata files (`.json`, `.yaml`, `.npz`, `.png` templates ~4.5 MB) are extracted once.
 * - `.onnx` files (177.77 MB) are NOT copied to disk; only 0-byte marker files are created so
 *   existing `File(dir, "model.onnx").isFile` probes succeed while `Session` maps the uncompressed
 *   `.onnx` directly from the APK via `AssetManager.openFd` + `FileChannel.map`.
 *
 * When [useMmap] is false (for File-vs-mmap ablation):
 * - `.onnx` files are extracted into `filesDir/rdocs_file/` so `OrtEnvironment.createSession(path)`
 *   reads them as regular files.
 */
public object AndroidAssetsSetup {

    public data class SetupResult(
        val rootDir: File,
        val extractedBytes: Long,
        val durationMs: Double,
        val useMmap: Boolean,
    )

    public fun prepare(context: Context, useMmap: Boolean = true, forceExtract: Boolean = false): SetupResult {
        val t0 = System.nanoTime()
        val folderName = if (useMmap) "rdocs_mmap" else "rdocs_file"
        val targetRoot = File(context.filesDir, folderName)
        val marker = File(targetRoot, ".prepared_v17_${if (useMmap) "mmap" else "file"}")

        var bytesWritten = 0L
        if (forceExtract || !marker.isFile) {
            if (targetRoot.exists()) {
                targetRoot.deleteRecursively()
            }
            targetRoot.mkdirs()
            bytesWritten = copyAssetTree(context.assets, "rdocs", targetRoot, skipOnnx = useMmap)
            marker.writeText("ok\n")
        }

        AndroidRuntimeConfig.assetManager = context.assets
        AndroidRuntimeConfig.modelsRoot = targetRoot.absolutePath
        AndroidRuntimeConfig.useMmap = useMmap
        AndroidRuntimeConfig.assetPrefix = "rdocs"

        val elapsedMs = (System.nanoTime() - t0) / 1e6
        return SetupResult(
            rootDir = targetRoot,
            extractedBytes = directorySizeBytes(targetRoot),
            durationMs = elapsedMs,
            useMmap = useMmap,
        )
    }

    public fun directorySizeBytes(dir: File): Long {
        if (!dir.exists()) return 0L
        var total = 0L
        dir.walkTopDown().forEach { f ->
            if (f.isFile) total += f.length()
        }
        return total
    }

    private fun copyAssetTree(assets: AssetManager, assetPath: String, destDir: File, skipOnnx: Boolean): Long {
        val entries = assets.list(assetPath) ?: return 0L
        if (entries.isEmpty()) {
            // Leaf file
            destDir.parentFile?.mkdirs()
            if (skipOnnx && assetPath.endsWith(".onnx", ignoreCase = true)) {
                destDir.createNewFile()
                return 0L
            }
            var copied = 0L
            assets.open(assetPath).use { input ->
                destDir.outputStream().use { output ->
                    copied = input.copyTo(output, bufferSize = 64 * 1024)
                }
            }
            return copied
        }
        destDir.mkdirs()
        var sum = 0L
        for (name in entries) {
            sum += copyAssetTree(assets, "$assetPath/$name", File(destDir, name), skipOnnx)
        }
        return sum
    }
}
