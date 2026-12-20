package net.russiandocs.android.scanner

import android.Manifest
import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PersistableBundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.core.content.ContextCompat
import kotlinx.coroutines.launch
import net.russiandocs.android.engine.DeviceProfileResolver

class MainActivity : ComponentActivity() {

    private val viewModel: ScannerViewModel by viewModels()
    private var hasCameraPermission by mutableStateOf(false)
    private var isCapturing by mutableStateOf(false)

    private val pickImageLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri != null) {
            viewModel.recognizeUri(uri)
        }
    }

    private val pickLinkedImageLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri != null) {
            viewModel.recognizeUriForLinking(uri)
        }
    }

    private val requestCameraLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        hasCameraPermission = granted
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        // Privacy by default: block screenshots & recent-apps thumbnail in release builds unconditionally.
        val allowScreenCapture = BuildConfig.DEBUG && intent?.getBooleanExtra(EXTRA_ALLOW_CAPTURE, false) == true
        if (!allowScreenCapture) {
            window.setFlags(
                WindowManager.LayoutParams.FLAG_SECURE,
                WindowManager.LayoutParams.FLAG_SECURE,
            )
        }

        hasCameraPermission = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.CAMERA,
        ) == PackageManager.PERMISSION_GRANTED

        setContent {
            RussianDocsScannerTheme {
                val snackbarHostState = remember { SnackbarHostState() }
                val uiScope = rememberCoroutineScope()
                val cameraController = remember { CameraCaptureController() }
                val resolvedProfile = remember(viewModel.selectedProfile) {
                    DeviceProfileResolver.resolve(this, viewModel.selectedProfile)
                }

                var showDemoSheet by remember { mutableStateOf(false) }
                var showSettingsSheet by remember { mutableStateOf(false) }
                var showPrivacyDialog by remember { mutableStateOf(false) }
                var editingField by remember { mutableStateOf<Pair<String, String>?>(null) }

                fun notify(message: String) {
                    uiScope.launch {
                        snackbarHostState.currentSnackbarData?.dismiss()
                        snackbarHostState.showSnackbar(
                            message = message,
                            duration = SnackbarDuration.Short,
                        )
                    }
                }

                LaunchedEffect(viewModel.statusNotice) {
                    val notice = viewModel.statusNotice ?: return@LaunchedEffect
                    notify(notice)
                    viewModel.consumeStatusNotice()
                }

                BackHandler(enabled = viewModel.pendingLinkBase != null) {
                    viewModel.cancelLinking()
                }

                Scaffold(
                    snackbarHost = { SnackbarHost(snackbarHostState) },
                    topBar = {
                        ScannerTopBar(
                            showBack = viewModel.uiState !is ScannerUiState.Home || viewModel.pendingLinkBase != null,
                            onBack = {
                                if (viewModel.pendingLinkBase != null) viewModel.cancelLinking()
                                else viewModel.resetToHome()
                            },
                            onOfflineClick = { showPrivacyDialog = true },
                            onSettingsClick = { showSettingsSheet = true },
                        )
                    },
                ) { innerPadding ->
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(innerPadding),
                    ) {
                        when (val s = viewModel.uiState) {
                            is ScannerUiState.Home -> {
                                val linkingContext = viewModel.pendingLinkBase?.let { base ->
                                    DocFormatting.expectedCompanionLabel(base.docType)?.let { expected ->
                                        LinkingContext(
                                            baseDocType = base.docType,
                                            expectedCompanionLabel = expected,
                                        )
                                    }
                                }
                                ScanHomeScreen(
                                    hasCameraPermission = hasCameraPermission,
                                    isCapturing = isCapturing,
                                    cameraController = cameraController,
                                    resolvedProfile = resolvedProfile,
                                    showDemoButton = BuildConfig.DEBUG,
                                    showDiagnostics = viewModel.showDiagnostics,
                                    linkingContext = linkingContext,
                                    onCancelLinking = { viewModel.cancelLinking() },
                                    onRequestCameraPermission = {
                                        requestCameraLauncher.launch(Manifest.permission.CAMERA)
                                    },
                                    onPhotoCaptured = { bytes ->
                                        isCapturing = false
                                        viewModel.recognizeBytes(bytes)
                                    },
                                    onCameraError = { err ->
                                        isCapturing = false
                                        notify(err)
                                    },
                                    onPickGallery = {
                                        pickImageLauncher.launch(arrayOf("image/*"))
                                    },
                                    onOpenDemoSheet = { showDemoSheet = true },
                                    onOpenSettings = { showSettingsSheet = true },
                                )
                            }

                            is ScannerUiState.Processing -> {
                                ProcessingScreen(
                                    state = s,
                                    onCancel = {
                                        if (viewModel.pendingLinkBase != null) viewModel.cancelLinking()
                                        else viewModel.resetToHome()
                                    },
                                )
                            }

                            is ScannerUiState.Result -> {
                                ResultScreen(
                                    data = s.data,
                                    showDiagnostics = viewModel.showDiagnostics,
                                    onCopyText = { label, text ->
                                        copySensitive(label, text)
                                        notify("Скопировано: $label")
                                    },
                                    onEditField = { key, currentVal ->
                                        editingField = key to currentVal
                                    },
                                    onShareAll = { text -> shareText(text) },
                                    onNewScan = { viewModel.resetToHome() },
                                    onAddLinkedSideCamera = { viewModel.startLinkingCompanion() },
                                    onAddLinkedSideGallery = { pickLinkedImageLauncher.launch(arrayOf("image/*")) },
                                )
                            }

                            is ScannerUiState.Unrecognized -> {
                                UnrecognizedScreen(
                                    state = s,
                                    onRetry = { viewModel.resetToHome() },
                                    onPickGallery = {
                                        pickImageLauncher.launch(arrayOf("image/*"))
                                    },
                                )
                            }
                        }
                    }

                    if (showDemoSheet) {
                        DemoPickerSheet(
                            onSelect = { demo -> viewModel.recognizeDemoAsset(demo.assetPath) },
                            onDismiss = { showDemoSheet = false },
                        )
                    }

                    if (showSettingsSheet) {
                        SettingsSheet(
                            selectedProfile = viewModel.selectedProfile,
                            resolvedProfile = resolvedProfile,
                            showDiagnostics = viewModel.showDiagnostics,
                            onSelectProfile = { profile -> viewModel.selectedProfile = profile },
                            onToggleDiagnostics = { enabled -> viewModel.showDiagnostics = enabled },
                            onDismiss = { showSettingsSheet = false },
                        )
                    }

                    if (showPrivacyDialog) {
                        PrivacyInfoDialog(onDismiss = { showPrivacyDialog = false })
                    }

                    editingField?.let { (key, initialVal) ->
                        val resultState = viewModel.uiState as? ScannerUiState.Result
                        if (resultState != null) {
                            EditFieldDialog(
                                label = DocFormatting.fieldLabel(key, resultState.data.docType),
                                initialValue = initialVal,
                                onSave = { updated ->
                                    viewModel.updateField(key, updated)
                                    editingField = null
                                    notify("Поле обновлено")
                                },
                                onDismiss = { editingField = null },
                            )
                        } else {
                            editingField = null
                        }
                    }
                }
            }
        }

        if (savedInstanceState == null) {
            handleIncomingIntent(intent)
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleIncomingIntent(intent)
    }

    private fun handleIncomingIntent(intent: Intent?) {
        if (intent == null) return
        if (BuildConfig.DEBUG) {
            val demoAsset = intent.getStringExtra(EXTRA_DEMO_ASSET)
            if (!demoAsset.isNullOrBlank()) {
                viewModel.recognizeDemoAsset(demoAsset)
                return
            }
        }
        if (intent.action == Intent.ACTION_SEND && intent.type?.startsWith("image/") == true) {
            val uri: Uri? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent.getParcelableExtra(Intent.EXTRA_STREAM)
            }
            if (uri != null) {
                viewModel.recognizeUri(uri)
            }
        }
    }

    private fun copySensitive(label: String, text: String) {
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        val clip = ClipData.newPlainText(label, text)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            clip.description.extras = PersistableBundle().apply {
                putBoolean(ClipDescription.EXTRA_IS_SENSITIVE, true)
            }
        }
        cm.setPrimaryClip(clip)
    }

    private fun shareText(text: String) {
        if (text.isBlank()) return
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, text)
        }
        startActivity(Intent.createChooser(shareIntent, "Отправить данные документа"))
    }

    companion object {
        const val EXTRA_DEMO_ASSET = "rdocs_demo_asset"
        const val EXTRA_ALLOW_CAPTURE = "rdocs_allow_capture"
    }
}
