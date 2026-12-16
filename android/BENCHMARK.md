# Android Offline Engine — Stage 0 Benchmark & GO/NO-GO Report

**Date:** 2026-12-16
**Branch:** `spike/android-offline-engine` (base: `main = b5440c8`)
**Scope:** Proof-of-concept validation of running the Kotlin `:docproc` pipeline 100% offline on Android (`minSdk = 29`, `compileSdk = 35`) with zero `INTERNET` permission, zero-copy `mmap` loading of `.onnx` directly from APK assets, `org.opencv:opencv:4.13.0`, and `com.microsoft.onnxruntime:onnxruntime-android:1.21.1`.

---

## 1. Verdict (Emulator Stage 0)

- **Emulator / Technical Architecture Gates:** **GO**
  - OpenCV 4.13.0 (`SIFT`, `BFMatcher`, `LineSegmentDetector`, `warpPerspective`) works out of the box on Android 15 (`arm64-v8a` & `x86_64`), all `.so` are 16 KB ELF + ZIP aligned.
  - ONNX Runtime `1.21.1` loads all 11 base-accurate `.onnx` models (`177.69 MB`) directly via `AssetManager.openFd` + `FileChannel.map` (`ByteBuffer`) with only **`4.21 MB`** extracted to `filesDir` (`97 ms` one-time setup).
  - **Accuracy:** **`15/15` document types** and **`190/190` OCR fields (0 diffs)** against golden `viewmodel.json` on all 15 base-profile synthetic conformance cases — in BOTH `LAZY_PINNED CPU` and `STAGED + XNNPACK (DETECTORS_ONLY) + noArena`.
  - **Memory breakthrough:** Disabling ORT per-session BFC arenas (`setCPUArenaAllocator(false)` + `setMemoryPatternOptimization(false)`) plus full stage-by-stage session lifecycle (`STAGED`) cut Peak PSS by **3.0×** (`1698.5 MB` → **`562.7 MB`** at 50 ms intra-run sampling) and steady-state End PSS by **5.0×** (`1379.3 MB` → **`276.9 MB`**).
  - **Privacy & Packaging:** `app-release-unsigned.apk` (`arm64-v8a`, R8 minified, `lintVitalRelease` clean) is **`226.86 MB`**, has **zero `INTERNET` permission**, all 11 `.onnx` are `STORED`, and passes `zipalign -c -P 16 4`.
- **Remaining Physical-Hardware Gate (before Stage 1 production sign-off):**
  - Numbers below were measured on Android 15 `x86_64` emulator (`sdk_gphone64_x86_64`, ~2.8 GB RAM). Real-device ARM64 latency, thermal throttling, and 4 GB / 6–8 GB phone PSS must still be confirmed on physical hardware (installable ARM64 APK is ready).

---

## 2. APK & Binary Audit

| Artifact | Size | `.so` count | `.onnx` STORED | 16 KB ELF (`PT_LOAD=16384`) | 16 KB ZIP offset (`mod 16384 == 0`) | `INTERNET` permission |
|---|---:|---:|---:|---|---|---|
| `app-release-unsigned.apk` (`arm64-v8a`) | **226.86 MB** | 4 (`41.27 MB`) | 11/11 (`177.69 MB`) | **PASS** (4/4) | **PASS** (`zipalign -c -P 16 4`) | **NONE** (`aapt2 dump permissions`) |
| `app-debug.apk` (`arm64-v8a` + `x86_64`) | 316.35 MB | 8 (`119.53 MB`) | 11/11 (`177.69 MB`) | **PASS** (8/8) | **PASS** | **NONE** |
| `app-debug-androidTest.apk` | 9.46 MB | 0 | 0 | N/A | N/A | N/A |

Native libraries in `arm64-v8a` release APK:
- `libopencv_java4.so`: `22.86 MB` (`PT_LOAD={16384}`)
- `libonnxruntime.so`: `17.08 MB` (`PT_LOAD={16384}`)
- `libc++_shared.so`: `1.23 MB` (`PT_LOAD={16384}`)
- `libonnxruntime4j_jni.so`: `0.10 MB` (`PT_LOAD={16384}`)

---

## 3. Platform Compatibility Findings

1. **Android ICU Regex (`StsMarks.kt`):**
   - Desktop OpenJDK supports the inline `(?U)` (`UNICODE_CHARACTER_CLASS`) flag. Android's `java.util.regex.Pattern` is backed by ICU4C, where Unicode character classes are always enabled and `(?U)` throws `PatternSyntaxException` at class init.
   - **Stage 0 workaround:** `android/engine/build.gradle.kts` strips `(?U)` when syncing `StsMarks.kt` (keeping `java/` untouched).
   - **Stage 1 action:** Fix cleanly in shared Kotlin `:docproc` (avoid `(?U)` or use explicit Unicode properties / platform-safe helper) while preserving JVM 17/17 conformance.
2. **Missing config file in asset sync:**
   - `OcrEngine` requires both `document_processing/config/models_path.yaml` and `document_processing/config/ocr_alphabets.json`. Both are now synced into `rdocs/document_processing/config/`.
3. **AGP `abiFilters` merging:**
   - `defaultConfig.ndk.abiFilters` unions with `buildTypes.release.ndk.abiFilters`. Moving `abiFilters` into `buildTypes.debug` and `buildTypes.release` separately produced the clean `226.86 MB` `arm64-v8a`-only release APK.

---

## 4. Conformance Results (`test02_conformance15BaseCases`)

Device: `Google sdk_gphone64_x86_64`, Android 15 (SDK 35), `intraOpThreads = 2`.
Config: `STAGED + XNNPACK (DETECTORS_ONLY) + disableCpuMemArena = true + mmap + PageRegistrar ON + imgSize = 1500`.

- **Init:** `85.5 ms`
- **Doc type accuracy:** **`15 / 15`** (100%)
- **Exact OCR field match vs `viewmodel.json`:** **`190 / 190`** (**0 diffs**)
- **Post-run Peak PSS across all 15 docs:** **`504.4 MB`** (flat plateau `342.8–504.4 MB`, zero OpenCV `Mat` leak)
- **Latency (emulator x86_64):** `p50 = 6248 ms`, `p95 = 9294 ms`

*(Earlier run in `LAZY_PINNED + CPU + arena ON` also achieved `15/15` doc types and `190/190` OCR fields, with `p50 = 6713 ms`, `p95 = 10599 ms`, and `peakPSS = 1607.8 MB`.)*

---

## 5. Isolated Ablation Table (`benchmark-results.csv`)

Each experiment ran in its **own fresh Android process** (`am instrument -e class ...#test03X`) to prevent native allocator (`scudo`) carryover. Peak PSS was sampled continuously every **50 ms** on a background thread during inference (captures intra-run transient spikes, not just post-run PSS). Workload per experiment: `INTPASSPORT_2011` (cold) + `STS_2019` + 5 warm mixed runs (`INTPASSPORT_2011`, `INTPASSPORT_1997`, `STS_2019`, `DL_2020`, `SNILS_1996`).

| Experiment | `mmap` | XNNPACK | Policy | `noArena` | `PageReg` | `imgSize` | Init ms | First ms | Warm p50 ms | Warm p95 ms | Peak PSS (50 ms) | End PSS | Sessions | Pass2011 | STS2019 |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eager_base_cpu` | true | OFF | EAGER_BASE | false | ON | 1500 | 2625.3 | 10057.5 | 5296.6 | 9245.9 | 1698.5 MB | 1379.3 MB | 11 | 11/11 | 16/16 |
| `lazy_pinned_cpu` | true | OFF | LAZY_PINNED | false | ON | 1500 | 52.4 | 13997.2 | 6529.1 | 9370.9 | 1673.2 MB | 1483.6 MB | 11 | 11/11 | 16/16 |
| `lazy_pinned_cpu_noarena` | true | OFF | LAZY_PINNED | **true** | ON | 1500 | 44.6 | 15314.6 | 6918.7 | 10013.7 | 748.8 MB | 434.5 MB | 11 | 11/11 | 16/16 |
| **`staged_cpu_noarena`** | true | OFF | **STAGED** | **true** | ON | 1500 | 45.2 | 13224.9 | 8032.8 | 10563.6 | **562.7 MB** | **276.9 MB** | 77 | **11/11** | **16/16** |
| **`staged_xnnpack_noarena`** | true | **DETECTORS_ONLY** | **STAGED** | **true** | ON | 1500 | 51.2 | 12351.6 | **6732.4** | 9835.6 | **721.1 MB** | 445.5 MB | 77 | **11/11** | **16/16** |
| `lazy_pinned_xnnpack_noarena` | true | DETECTORS_ONLY | LAZY_PINNED | true | ON | 1500 | 45.9 | 12201.3 | **6189.4** | **9067.9** | 1109.5 MB | 786.1 MB | 11 | 11/11 | 16/16 |
| `staged_xnnpack_pagereg_off` | true | DETECTORS_ONLY | STAGED | true | **OFF** | 1500 | 56.4 | 5766.4 | 4648.8 | 4782.0 | 527.8 MB | 451.4 MB | 77 | **9/11** | 16/16 |
| `staged_xnnpack_2048px` | true | DETECTORS_ONLY | STAGED | true | ON | 2048 | 50.5 | 13896.2 | 7306.2 | 9629.4 | 901.7 MB | 449.0 MB | 77 | 11/11 | 16/16 |
| `staged_xnnpack_file_io` | **false** | DETECTORS_ONLY | STAGED | true | ON | 1500 | 42.7 | 12887.1 | 7269.3 | 9766.0 | 771.7 MB | 431.1 MB | 77 | 11/11 | 16/16 |

### Key Conclusions for Production Architecture
1. **Default memory settings (`disableCpuMemArena = true` + `setMemoryPatternOptimization(false)` + `mmap`):** Mandatory. Alone cuts `LAZY_PINNED` Peak PSS from `1673 MB` to `749 MB` and End PSS from `1484 MB` to `435 MB`.
2. **Adaptive runtime profile by device RAM (`ActivityManager.MemoryInfo.totalMem`):**
   - `<= 4 GB RAM`: `STAGED + CPU + noArena` (`563 MB` intra-run Peak PSS, `277 MB` steady-state).
   - `6 GB RAM`: `STAGED + XNNPACK (DETECTORS_ONLY) + noArena` (`721 MB` Peak PSS, `446 MB` steady-state, faster warm p50).
   - `>= 8 GB RAM`: `LAZY_PINNED + XNNPACK (DETECTORS_ONLY) + noArena` (`1110 MB` Peak PSS, fastest `6.19 s` warm p50 on emulator, zero session reload overhead between documents).
3. **`PageRegistrar` must stay ON:** Turning it off degrades `INTPASSPORT_2011` from `11/11` to `9/11` fields. Notice it also accounts for ~193 MB transient peak during passport SIFT/RANSAC — a good Stage 2 optimization target without disabling registration.
4. **`mmap` strictly beats `File I/O`:** Saves `178 MB` of internal storage, is slightly faster (`6732` vs `7269 ms`), and uses less Peak PSS (`721` vs `772 MB`).
5. **`imgSize = 1500` strictly beats `2048`:** Same `11/11` + `16/16` accuracy with `180 MB` lower Peak PSS (`721` vs `902 MB`) and faster runtime.

---

## 6. Next Steps
1. Verify `arm64-v8a` APK latency/PSS on a physical Android phone (real ARM64 NEON/FP16 XNNPACK speedup vs emulator).
2. UX/UI implementation & emulator visual QA (Material 3 / Jetpack Compose camera + gallery + Share Intent flow, stage progress, document preview, Russian field labels, validation badges, one-tap copy presets).
