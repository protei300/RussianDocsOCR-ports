plugins {
    alias(libs.plugins.androidLibrary)
    alias(libs.plugins.kotlinSerialization)
}

val generatedDocprocSrcDir = file("build/generated/docprocSources")

val syncDocprocSources by tasks.registering(Sync::class) {
    inputs.property("androidIcuFix", "strip-U-v1")
    from("../../java/docproc/src/main/kotlin") {
        exclude(
            "net/russiandocs/docproc/NativeLibraries.kt",
            "net/russiandocs/docproc/config/ModelPaths.kt",
            "net/russiandocs/docproc/inference/Session.kt",
            "net/russiandocs/docproc/pipeline/Recognizer.kt",
        )
        // Android ICU regex enables Unicode character classes by default and rejects JVM's (?U) flag.
        filesMatching("**/StsMarks.kt") {
            filter { line -> line.replace("(?U)", "") }
        }
    }
    into(generatedDocprocSrcDir)
}

android {
    namespace = "net.russiandocs.android.engine"
    compileSdk = 35

    defaultConfig {
        minSdk = 29
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        consumerProguardFiles("consumer-rules.pro")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    sourceSets {
        getByName("main") {
            kotlin.directories.add(generatedDocprocSrcDir.path)
        }
    }
}

tasks.named("preBuild") {
    dependsOn(syncDocprocSources)
}

dependencies {
    api(libs.onnxruntimeAndroid)
    api(libs.opencvAndroid)
    api(libs.kotlinxSerializationJson)
    implementation(libs.androidxCoreKtx)

    testImplementation(libs.junit)
    androidTestImplementation(libs.androidxTestExtJunit)
    androidTestImplementation(libs.androidxTestRunner)
}
