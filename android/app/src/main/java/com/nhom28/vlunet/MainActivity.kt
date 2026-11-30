package com.nhom28.vlunet

import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AutoFixHigh
import androidx.compose.material.icons.outlined.CenterFocusStrong
import androidx.compose.material.icons.outlined.Layers
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.ui.graphics.Color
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

private val lightColors = lightColorScheme(
    primary = Color(0xFF006A60), onPrimary = Color.White,
    primaryContainer = Color(0xFF9EF2E4), onPrimaryContainer = Color(0xFF00201C),
    secondaryContainer = Color(0xFFCCE8E2), onSecondaryContainer = Color(0xFF05201C),
)
private val darkColors = darkColorScheme(
    primary = Color(0xFF82D5C8), onPrimary = Color(0xFF003731),
    primaryContainer = Color(0xFF005048), onPrimaryContainer = Color(0xFF9EF2E4),
    secondaryContainer = Color(0xFF334B47), onSecondaryContainer = Color(0xFFCCE8E2),
)

private class Tab(val route: String, val label: String, val title: String, val icon: androidx.compose.ui.graphics.vector.ImageVector)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        for (name in MODELS) {
            val size = runCatching { assets.openFd("models/$name").use { "${it.length} bytes" } }.getOrDefault("THIẾU")
            Log.i(TAG, "model $name: $size")
        }
        setContent {
            MaterialTheme(colorScheme = if (isSystemInDarkTheme()) darkColors else lightColors) { App(viewModel()) }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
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
        Tab("restore", "Khôi phục", "Khôi phục ảnh", Icons.Outlined.AutoFixHigh),
        Tab("detect", "Phát hiện", "Phát hiện vật thể", Icons.Outlined.CenterFocusStrong),
        Tab("segment", "Phân đoạn", "Phân đoạn đối tượng", Icons.Outlined.Layers),
        Tab("benchmark", "Benchmark", "Đo tốc độ", Icons.Outlined.Speed),
    )
    val current = tabs.firstOrNull { it.route == entry?.destination?.route } ?: tabs[0]
    Scaffold(
        topBar = { CenterAlignedTopAppBar(title = { Text(current.title) }) },
        bottomBar = {
            NavigationBar {
                tabs.forEach { tab ->
                    NavigationBarItem(
                        selected = current === tab,
                        onClick = {
                            nav.navigate(tab.route) {
                                popUpTo(nav.graph.startDestinationId) { saveState = true }
                                launchSingleTop = true
                                restoreState = true
                            }
                        },
                        icon = { Icon(tab.icon, null) },
                        label = { Text(tab.label) },
                    )
                }
            }
        },
    ) { padding ->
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
