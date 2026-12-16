package net.russiandocs.docproc

import org.opencv.android.OpenCVLoader

/**
 * Android implementation of [NativeLibraries].
 *
 * Replaces the desktop filesystem-scanning loader with OpenCV Android's standard `initLocal()`,
 * which loads `libopencv_java4.so` packaged inside the APK `jniLibs`.
 */
public object NativeLibraries {

    @Volatile
    private var loaded = false

    private val gate = Any()

    @JvmStatic
    public fun load(openCvHome: String? = null, toolchainBin: String? = null) {
        if (loaded) return
        synchronized(gate) {
            if (loaded) return
            val ok = OpenCVLoader.initLocal()
            check(ok) { "Failed to initialize OpenCV Android native library (OpenCVLoader.initLocal() returned false)" }
            loaded = true
        }
    }

    @JvmStatic
    public fun checkWindowsRuntime(cause: Throwable): Throwable = cause
}
