plugins {
    alias(libs.plugins.androidApplication)
    alias(libs.plugins.kotlinSerialization)
    alias(libs.plugins.kotlinCompose)
}

// Locate local model weights root without committing any binaries to git.
// Checks -PrdocsModelsRoot, env RDOCS_MODELS_ROOT, ../reference, and sibling C:\Projects\RussianDocs.
val modelsRootDir: File = run {
    val candidates = listOfNotNull(
        (findProperty("rdocsModelsRoot") as String?)?.let { file(it) },
        System.getenv("RDOCS_MODELS_ROOT")?.let { file(it) },
        file("../../reference"),
        file("../../../RussianDocs"),
    )
    candidates.firstOrNull { File(it, "document_processing/models/Borders/ONNX/model.onnx").isFile }
        ?: file("../../reference")
}

val referenceRootDir: File = file("../../reference")

val generatedAssetsDir = file("build/generated/rdocsAssets")
val generatedDebugDemoAssetsDir = file("build/generated/rdocsDebugDemoAssets")
val generatedTestAssetsDir = file("build/generated/rdocsTestAssets")

// Base-accurate + QualityNet v2 + StampOCR v4 profile (11 models, ~184 MB uncompressed .onnx via mmap) covering 16 types including registration stamps.
val baseModelSubdirs = listOf(
    "Borders",
    "DocDetect",
    "DocTypeAngles",
    "OCR/cyrillic_accurate",
    "OCR/latin_accurate",
    "OCR/stamp_v4",
    "QualityNet",
    "RegistrationStamps",
    "StampFields",
    "TextFields",
    "Words",
)

val requireModels: Boolean =
    (findProperty("rdocsRequireModels") as String?)?.toBooleanStrictOrNull() ?: false

val syncModelsAssets by tasks.registering(Sync::class) {
    into(generatedAssetsDir)
    val modelsDir = File(modelsRootDir, "document_processing/models")
    val configDir = File(referenceRootDir, "document_processing/config")
    val templatesDir = File(referenceRootDir, "document_processing/pipeline_modules/page_registration/templates")

    doFirst {
        if (requireModels) {
            val missing = baseModelSubdirs.filterNot { File(modelsDir, "$it/ONNX/model.onnx").isFile }
            require(missing.isEmpty()) {
                "Missing required ONNX model weights under $modelsDir: ${missing.joinToString(", ")}"
            }
        }
    }

    from(configDir) {
        include("models_path.yaml", "ocr_alphabets.json")
        into("rdocs/document_processing/config")
    }
    from(templatesDir) {
        into("rdocs/document_processing/pipeline_modules/page_registration/templates")
    }
    for (sub in baseModelSubdirs) {
        val src = File(modelsDir, "$sub/ONNX")
        if (src.isDirectory) {
            from(src) {
                include("model.onnx", "model.json", "resources/**")
                into("rdocs/document_processing/models/$sub/ONNX")
            }
        }
    }
    from(File(referenceRootDir, "document_processing/models.lock.json")) {
        into("rdocs/document_processing")
    }
}

// 15 synthetic conformance cases for instrumented testing (excluded from release APK).
val baseConformanceCases = listOf(
    "BIRTHCERT_1998-synth_01_BIRTHCERT_1998",
    "BIRTHCERT_2018-synth_01_BIRTHCERT_2018",
    "DLBACK_ALL-synth_01_DLBACK_ALL",
    "DL_2011-synth_01_DL_2011",
    "DL_2020-synth_01_DL_2020",
    "EXTPASSPORTBIO_2007-synth_01_EXTPASSPORTBIO_2007",
    "EXTPASSPORT_2003-synth_01_EXTPASSPORT_2003",
    "INTPASSPORT_1997-synth_01_INTPASSPORT_1997",
    "INTPASSPORT_2011-synth_01_INTPASSPORT_2011",
    "INTPASSPORTADDR_ALL-synth_01_INTPASSPORTADDR_ALL",
    "SNILS_1996-synth_01_SNILS_1996",
    "SNILS_2019-synth_01_SNILS_2019",
    "STSBACK_1996-synth_01_STSBACK_1996",
    "STSBACK_2019-synth_01_STSBACK_2019",
    "STS_1996-synth_01_STS_1996",
    "STS_2019-synth_01_STS_2019",
)

val syncDebugDemoAssets by tasks.registering(Sync::class) {
    into(generatedDebugDemoAssetsDir)
    val matDir = File(referenceRootDir, "conformance/material")
    val demoFiles = listOf(
        "INTPASSPORT_2011/synth_01_INTPASSPORT_2011.jpg",
        "INTPASSPORTADDR_ALL/synth_01_INTPASSPORTADDR_ALL.jpg",
        "STS_2019/synth_01_STS_2019.jpg",
        "DL_2020/synth_01_DL_2020.jpg",
        "SNILS_1996/synth_01_SNILS_1996.jpg",
    )
    for (rel in demoFiles) {
        val f = File(matDir, rel)
        if (f.isFile) {
            from(f) { into("demo") }
        }
    }
}

val syncConformanceTestAssets by tasks.registering(Sync::class) {
    into(generatedTestAssetsDir)
    val matDir = File(referenceRootDir, "conformance/material")
    val casesDir = File(referenceRootDir, "conformance/cases")
    for (slug in baseConformanceCases) {
        val docType = slug.substringBefore("-")
        val stem = slug.substringAfter("-")
        from(File(matDir, "$docType/$stem.jpg")) {
            into("conformance/material/$docType")
        }
        from(File(casesDir, "$slug/viewmodel.json")) {
            into("conformance/cases/$slug")
        }
        from(File(casesDir, "$slug/stages/doctype.label.json")) {
            into("conformance/cases/$slug/stages")
        }
    }
}

// Release builds package only arm64-v8a; debug/test builds also include x86_64 for local Android 15 emulator.
val abiMode = (findProperty("rdocsAbis") as String?) ?: "both"
val appVersionCode = (findProperty("rdocsVersionCode") as String?)?.toIntOrNull() ?: 11
val appVersionName = (findProperty("rdocsVersionName") as String?)?.takeIf { it.isNotBlank() } ?: "0.6.0"

val releaseStoreFilePath = (findProperty("rdocsSigningStoreFile") as String?)
    ?: System.getenv("RDOCS_SIGNING_STORE_FILE")
val releaseStorePassword = (findProperty("rdocsSigningStorePassword") as String?)
    ?: System.getenv("RDOCS_SIGNING_STORE_PASSWORD")
val releaseKeyAlias = (findProperty("rdocsSigningKeyAlias") as String?)
    ?: System.getenv("RDOCS_SIGNING_KEY_ALIAS")
val releaseKeyPassword = (findProperty("rdocsSigningKeyPassword") as String?)
    ?: System.getenv("RDOCS_SIGNING_KEY_PASSWORD")
val hasReleaseSigning = !releaseStoreFilePath.isNullOrBlank() &&
    !releaseStorePassword.isNullOrBlank() &&
    !releaseKeyAlias.isNullOrBlank() &&
    !releaseKeyPassword.isNullOrBlank()

android {
    namespace = "net.russiandocs.android.scanner"
    compileSdk = 35

    defaultConfig {
        applicationId = "net.russiandocs.android.scanner"
        minSdk = 29
        targetSdk = 35
        versionCode = appVersionCode
        versionName = appVersionName
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    if (hasReleaseSigning) {
        signingConfigs {
            create("release") {
                storeFile = file(releaseStoreFilePath!!)
                storePassword = releaseStorePassword
                keyAlias = releaseKeyAlias
                keyPassword = releaseKeyPassword
                enableV1Signing = true
                enableV2Signing = true
                enableV3Signing = true
            }
        }
    }

    buildTypes {
        debug {
            applicationIdSuffix = ".debug"
            versionNameSuffix = "-dev"
            manifestPlaceholders["appLabel"] = "RussianDocs Dev"
            ndk {
                if (abiMode == "arm64") {
                    abiFilters += listOf("arm64-v8a")
                } else {
                    abiFilters += listOf("arm64-v8a", "x86_64")
                }
            }
        }
        release {
            manifestPlaceholders["appLabel"] = "RussianDocs Сканер"
            isMinifyEnabled = true
            isShrinkResources = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
            if (hasReleaseSigning) {
                signingConfig = signingConfigs.getByName("release")
            }
            // Keep release APK arm64-only
            ndk {
                abiFilters += listOf("arm64-v8a")
            }
        }
    }

    androidResources {
        // Keep .onnx uncompressed inside APK so AssetManager.openFd + FileChannel.map() works directly!
        noCompress += "onnx"
    }

    packaging {
        jniLibs {
            // Required for 16 KB page alignment on Android 15+
            useLegacyPackaging = false
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    sourceSets {
        getByName("main") {
            assets.directories.add(generatedAssetsDir.path)
        }
        getByName("debug") {
            assets.directories.add(generatedDebugDemoAssetsDir.path)
        }
        getByName("androidTest") {
            assets.directories.add(generatedTestAssetsDir.path)
        }
    }
}

tasks.named("preBuild") {
    dependsOn(syncModelsAssets, syncDebugDemoAssets, syncConformanceTestAssets)
}

dependencies {
    implementation(project(":engine"))
    implementation(libs.androidxCoreKtx)
    implementation(libs.androidxAppcompat)
    implementation(libs.androidxActivityKtx)
    implementation(libs.androidxActivityCompose)
    implementation(libs.material)
    implementation(libs.kotlinxCoroutinesAndroid)

    implementation(platform(libs.composeBom))
    implementation(libs.composeUi)
    implementation(libs.composeUiGraphics)
    implementation(libs.composeUiToolingPreview)
    implementation(libs.composeMaterial3)
    implementation(libs.composeMaterialIcons)

    implementation(libs.cameraxCore)
    implementation(libs.cameraxCamera2)
    implementation(libs.cameraxLifecycle)
    implementation(libs.cameraxView)

    testImplementation(libs.junit)
    androidTestImplementation(libs.androidxTestExtJunit)
    androidTestImplementation(libs.androidxTestRunner)
    androidTestImplementation(libs.junit)
}
