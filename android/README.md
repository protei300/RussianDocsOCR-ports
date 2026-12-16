# RussianDocsOCR Android — Offline Scanner & Engine (`:engine` + `:app`)

100% offline Android SDK (`:engine`) and Material 3 Jetpack Compose scanner application (`:app`) built on the shared Kotlin `:docproc` pipeline (`../java/docproc`), `org.opencv:opencv:4.13.0`, and `com.microsoft.onnxruntime:onnxruntime-android:1.21.1`.

## Architecture & Privacy Guarantees

- **Zero network permission:** `AndroidManifest.xml` deliberately omits `android.permission.INTERNET` (verified in CI via `aapt2 dump permissions`).
- **Zero-copy `mmap` model loading:** `.onnx` weights are packaged uncompressed (`noCompress += "onnx"`) and memory-mapped directly from the APK via `AssetManager.openFd` + `FileChannel.map` → `OrtEnvironment.createSession(ByteBuffer)`. Only ~4.2 MB of JSON/YAML configs and registration templates are extracted to `filesDir`.
- **16 KB page alignment (Android 15–17+):** `useLegacyPackaging = false` + 16 KB ELF-aligned `OpenCV 4.13.0` and `ONNX Runtime 1.21.1` `.so` libraries (verified in CI via `zipalign -c -P 16 4`).
- **In-memory PII hygiene:** `FLAG_SECURE` in release builds, `RunOptions(wipeImages = true)` zeroes intermediate OpenCV `Mat` buffers on close, and clipboard copies set `ClipDescription.EXTRA_IS_SENSITIVE = true` on Android 13+.
- **Adaptive RAM profiles:** `DeviceProfileResolver` automatically selects the safest/fastest execution mode based on device RAM (`<= 4.5 GB`: `STAGED + CPU + noArena`, `4.5–7.5 GB`: `STAGED + XNNPACK (detectors) + noArena`, `>= 7.5 GB`: `LAZY_PINNED + XNNPACK (detectors) + noArena`).
- **Supported documents (16 types):** Internal & external Russian passports, residence registration pages with handwritten & printed stamps (`StampOCR v4` + `StampFields` + `RegistrationStamps`), STS (front/back), driver licenses (front/back), SNILS, and birth certificates.

## Prerequisites & Fetching Weights

Model weights are **never** committed to git. Before building a full APK with weights:

```bash
# From repo root, fetch the pinned weights into reference/document_processing/models:
cd reference
python scripts/fetch_models.py --jobs 8
```

Or point Gradle at an existing local weights directory via `-PrdocsModelsRoot=/path/to/RussianDocs` or environment variable `RDOCS_MODELS_ROOT`.

## Building

```bash
cd android

# arm64-v8a-only debug APK (fast install for physical phones, includes demo samples):
./gradlew :app:assembleDebug -PrdocsAbis=arm64

# Minified arm64-v8a release APK (unsigned by default):
./gradlew :app:assembleRelease

# Signed arm64-v8a release APK with mandatory bundled models:
./gradlew :app:assembleRelease \
  -PrdocsAbis=arm64 \
  -PrdocsRequireModels=true \
  -PrdocsVersionName=0.1.0 \
  -PrdocsVersionCode=1 \
  -PrdocsSigningStoreFile=/path/to/release.p12 \
  -PrdocsSigningStorePassword=... \
  -PrdocsSigningKeyAlias=... \
  -PrdocsSigningKeyPassword=...

# Android library AAR (:engine):
./gradlew :engine:assembleRelease

# Instrumented benchmark & conformance suite (requires emulator or phone via adb):
./gradlew :app:assembleDebug :app:assembleAndroidTest
```

## Releases

Signed `arm64-v8a` APKs with pinned ONNX weights and `SHA256SUMS.txt` are built and published by [`.github/workflows/android-release.yml`](../.github/workflows/android-release.yml) on tags `android-v*` (or manual `workflow_dispatch`). Signing credentials live only in GitHub Actions secrets (`ANDROID_KEYSTORE_BASE64`, `ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS`, `ANDROID_KEY_PASSWORD`) or local env vars (`RDOCS_SIGNING_*`) outside the repository.

## Benchmarks

See [BENCHMARK.md](BENCHMARK.md) for emulator (`x86_64`, Android 15) and physical device (`OnePlus 12 / Snapdragon 8 Gen 3`, Android 17 `arm64-v8a`) latency, Peak PSS, conformance accuracy (`15/15` base doc types, `190/190` OCR fields, `StampOCR v4` parity), and ablation results.
