import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

// Model (.tflite) và ảnh test nằm ngoài project (../models, ../data/test_images), copy vào assets khi build.
val genAssets = layout.buildDirectory.dir("genAssets")
val copyAssets = tasks.register<Sync>("copyAssets") {
    from(rootProject.file("../models")) { include("*.tflite"); into("models") }
    from(rootProject.file("../data/test_images")) { include("*/input/*.png", "*/gt/*.png"); into("test_images") }
    into(genAssets)
}
// Số liệu tham chiếu Python cho instrumented test (đối chiếu trên máy/emulator).
val genTestAssets = layout.buildDirectory.dir("genTestAssets")
val copyTestAssets = tasks.register<Sync>("copyTestAssets") {
    from(rootProject.file("../colab/yolo_ref_results.csv"))
    from(rootProject.file("../data/ref/tflite_tiled")) { include("*/*.png"); into("ref") }
    into(genTestAssets)
}
tasks.named("preBuild") { dependsOn(copyAssets, copyTestAssets) }

// Keystore release để ngoài project: file properties gồm storeFile, storePassword, keyAlias, keyPassword.
val ks = file(System.getenv("NHOM28_KEYSTORE_PROPS") ?: "F:/Android/keystore/keystore.properties")

android {
    namespace = "com.nhom28.vlunet"
    compileSdk = 35
    defaultConfig {
        applicationId = "com.nhom28.vlunet"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk { abiFilters += listOf("arm64-v8a", "x86_64") } // điện thoại + emulator
    }
    if (ks.exists()) signingConfigs.create("release") {
        val p = Properties().apply { ks.inputStream().use { load(it) } }
        storeFile = file(p.getProperty("storeFile"))
        storePassword = p.getProperty("storePassword")
        keyAlias = p.getProperty("keyAlias")
        keyPassword = p.getProperty("keyPassword")
    }
    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("release")
        }
    }
    sourceSets["main"].assets.srcDir(genAssets)
    sourceSets["androidTest"].assets.srcDir(genTestAssets)
    androidResources { noCompress += "tflite" } // bắt buộc để memory-map model
    buildFeatures { compose = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }

dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.06.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.navigation:navigation-compose:2.9.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.1")
    implementation("com.google.ai.edge.litert:litert:2.4.1")
    implementation("com.google.ai.edge.litert:litert-gpu:2.4.1")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
}
