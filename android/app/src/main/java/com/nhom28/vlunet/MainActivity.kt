package com.nhom28.vlunet

import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalView
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.nhom28.vlunet.ui.BenchmarkScreen
import com.nhom28.vlunet.ui.EvalScreen
import com.nhom28.vlunet.ui.RestoreScreen
import com.nhom28.vlunet.ui.StatusBar

private val MODELS = listOf(
    "clip_encoder_fp32.tflite", "vlunet_256_fp32.tflite", "yolo11n_fp32.tflite", "yolo11n-seg_fp32.tflite",
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        for (name in MODELS) {
            val size = runCatching { assets.openFd("models/$name").use { "${it.length} bytes" } }.getOrDefault("THIẾU")
            Log.i(TAG, "model $name: $size")
        }
        setContent { MaterialTheme { App(viewModel()) } }
    }
}

@Composable
private fun App(vm: AppViewModel) {
    val nav = rememberNavController()
    val entry by nav.currentBackStackEntryAsState()
    val view = LocalView.current
    DisposableEffect(vm.busy) {
        view.keepScreenOn = vm.busy
        onDispose { view.keepScreenOn = false }
    }
    val tabs = listOf(
        Triple("restore", "Khôi phục", "🖼"),
        Triple("detect", "Phát hiện", "🔲"),
        Triple("segment", "Phân đoạn", "🎭"),
        Triple("benchmark", "Benchmark", "⏱"),
    )
    Scaffold(bottomBar = {
        NavigationBar {
            tabs.forEach { (route, label, icon) ->
                NavigationBarItem(
                    selected = entry?.destination?.route == route,
                    onClick = {
                        nav.navigate(route) {
                            popUpTo(nav.graph.startDestinationId) { saveState = true }
                            launchSingleTop = true
                            restoreState = true
                        }
                    },
                    icon = { Text(icon) },
                    label = { Text(label) },
                )
            }
        }
    }) { padding ->
        Column(Modifier.fillMaxSize().padding(padding)) {
            StatusBar(vm)
            NavHost(nav, startDestination = "restore") {
                composable("restore") { RestoreScreen(vm) }
                composable("detect") { EvalScreen(vm, segmentation = false) }
                composable("segment") { EvalScreen(vm, segmentation = true) }
                composable("benchmark") { BenchmarkScreen(vm) }
            }
        }
    }
}
