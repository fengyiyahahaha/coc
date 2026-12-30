import java.net.URI
import java.security.MessageDigest
import java.time.LocalDateTime
import java.time.ZoneId

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}

android {
    namespace = "com.cocvision.demo"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.cocvision.demo"
        minSdk = 24
        targetSdk = 35
        versionCode = 23
        versionName = "1.8.2 手机地图下沿适配 本地测试版"
        ndk {

            abiFilters += if (project.hasProperty("outside")) listOf("arm64-v8a") else listOf("arm64-v8a", "x86_64")
        }
    }

    buildTypes {

        debug { buildConfigField("long", "EXPIRES", "0L"); buildConfigField("long", "BUILT", "0L") }
        release {
            val day = (project.findProperty("expires") as String?)?.let { LocalDateTime.parse(it).atZone(ZoneId.systemDefault()).toInstant().toEpochMilli() } ?: 0L
            buildConfigField("long", "EXPIRES", "${day}L"); buildConfigField("long", "BUILT", "${System.currentTimeMillis()}L")
            isMinifyEnabled = false

            signingConfig = signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        viewBinding = true
        buildConfig = true
    }
    androidResources {

        noCompress += "onnx"
    }
}

// The wheel build tag matters. Some older ARM64 builds of the same version
// contain 4 KiB-only ELF segments. Keep both ABI sets reproducible.
val wheelDir = layout.buildDirectory.dir("phone-wheels").get().asFile
val wheelLock = file("phone-wheels.sha256")
val wheelMirror = providers.environmentVariable("ZHENYAN_WHEELS").orNull
val offlineBuild = gradle.startParameter.isOffline
val verifyPhoneWheels by tasks.registering {
    inputs.file(wheelLock)
    doLast {
        wheelDir.mkdirs()
        val locked = wheelLock.readLines().associate {
            val (sha, name) = it.trim().split("  ")
            name to sha
        }
        check(wheelDir.list().orEmpty().all { it in locked }) { "Unexpected file in $wheelDir" }
        for ((name, sha) in locked) {
            check(name.matches(Regex("[a-zA-Z0-9_.-]+[.]whl")))
            val dest = File(wheelDir, name)
            val bytes = when {
                dest.isFile -> dest.readBytes()
                wheelMirror != null -> File(wheelMirror, name).readBytes()
                else -> {
                    check(!offlineBuild) { "Set ZHENYAN_WHEELS to a directory containing $name" }
                    val pkg = name.substringBefore('-').replace('_', '-')
                    val url = URI("https://chaquo.com/pypi-13.1/$pkg/$name").toURL()
                    url.openConnection().apply {
                        connectTimeout = 20000
                        readTimeout = 90000
                    }.getInputStream().use { it.readBytes() }
                }
            }
            val actual = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
            check(sha == actual) { "SHA-256 mismatch for $name" }
            if (!dest.isFile) dest.writeBytes(bytes)
        }
    }
}
tasks.matching { it.name.startsWith("install") && it.name.endsWith("PythonRequirements") }.configureEach {
    dependsOn(verifyPhoneWheels)
    inputs.file(wheelLock)
}

chaquopy {
    defaultConfig {
        version = "3.13"

        System.getenv("BUILD_PYTHON")?.let { buildPython(it) }
        pip {
            options("--no-index", "--find-links", wheelDir.absolutePath)
            install("numpy==1.26.2")
            install("pillow==11.0.0")
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")

    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
}
