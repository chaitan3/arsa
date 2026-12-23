plugins {
    id("com.android.application")
}

val userHome = System.getProperty("user.home")
val ndkPath = System.getenv("ANDROID_NDK_HOME")
    ?: System.getenv("ANDROID_NDK_ROOT")
    ?: "$userHome/root-my-galaxy/android-ndk-r27d"
val cargoBin = System.getenv("CARGO") ?: "$userHome/.cargo/bin/cargo"
val workspaceRoot = rootProject.projectDir.parentFile
val ndkBin = "$ndkPath/toolchains/llvm/prebuilt/linux-x86_64/bin"

data class RustTarget(val triple: String, val abi: String, val clangPrefix: String, val envKey: String)

val rustTargets = listOf(
    RustTarget("aarch64-linux-android", "arm64-v8a", "aarch64-linux-android26", "aarch64_linux_android"),
    RustTarget("x86_64-linux-android", "x86_64", "x86_64-linux-android26", "x86_64_linux_android"),
)

android {
    namespace = "dev.arsa.client"
    compileSdk = 36

    defaultConfig {
        applicationId = "dev.arsa.client"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        ndk {
            abiFilters += rustTargets.map { it.abi }
        }
    }

    buildFeatures {
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }

    sourceSets {
        getByName("main") {
            jniLibs.srcDir("src/main/jniLibs")
        }
    }

    packaging {
        jniLibs.useLegacyPackaging = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21)
    }
}

dependencies {
    // Material 3 setup UI only; all client/media/input logic lives in Rust.
    implementation("androidx.appcompat:appcompat:1.7.1")
    implementation("com.google.android.material:material:1.14.0")
}

val rustBuildTasks = rustTargets.map { target ->
    val soFile = File(workspaceRoot, "target/${target.triple}/release/libarsa_android.so")
    val buildTask = tasks.register<Exec>("buildRust-${target.abi}") {
        group = "build"
        description = "Build the shared Rust core + Android adapter for ${target.abi}"
        workingDir = workspaceRoot
        commandLine(
            cargoBin, "build", "--release", "-p", "arsa-android",
            "--target", target.triple,
        )
        environment("CC_${target.envKey}", "$ndkBin/${target.clangPrefix}-clang")
        environment("AR_${target.envKey}", "$ndkBin/llvm-ar")
        environment("ANDROID_NDK_HOME", ndkPath)
        environment(
            "CARGO_TARGET_${target.envKey.uppercase()}_LINKER",
            "$ndkBin/${target.clangPrefix}-clang",
        )
        outputs.file(soFile)
        outputs.upToDateWhen { false }
    }
    val copyTask = tasks.register<Copy>("copyRustLib-${target.abi}") {
        dependsOn(buildTask)
        from(soFile)
        into(layout.projectDirectory.dir("src/main/jniLibs/${target.abi}"))
    }
    copyTask
}

tasks.named("preBuild") {
    dependsOn(rustBuildTasks)
}
