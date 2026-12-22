package net.russiandocs.android.scanner

import android.graphics.Bitmap
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.Badge
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.Description
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.ErrorOutline
import androidx.compose.material.icons.rounded.ExpandLess
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.Shield
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.VerifiedUser
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material.icons.rounded.ZoomIn
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.ListItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import net.russiandocs.android.engine.PerformanceProfile
import net.russiandocs.android.engine.ResolvedRuntimeProfile
import net.russiandocs.docproc.pipeline.FieldChecks
import net.russiandocs.docproc.pipeline.FieldVerdict
import net.russiandocs.docproc.pipeline.LinkedDocuments
import net.russiandocs.docproc.pipeline.QualityGateResult
import net.russiandocs.docproc.registration.ReadStampEntry
import java.util.Locale

data class LinkedSideInfo(
    val docType: String,
    val confidence: Double,
    val previewBitmap: Bitmap?,
    val qualityGate: QualityGateResult? = null,
    val licenceNumberMatch: String = LinkedDocuments.MATCH_NOT_APPLICABLE,
)

data class LinkingContext(
    val baseDocType: String,
    val expectedCompanionLabel: String,
)

data class ScanSuccessState(
    val docType: String,
    val confidence: Double,
    val fields: Map<String, String>,
    val normalizedDates: Map<String, String>,
    val fieldChecks: Map<String, FieldVerdict>,
    val quality: Map<String, String>,
    val qualityGate: QualityGateResult? = null,
    val leasingDetected: Boolean,
    val stamps: List<ReadStampEntry> = emptyList(),
    val previewBitmap: Bitmap?,
    val linkedSide: LinkedSideInfo? = null,
    val runMs: Double,
    val peakPssMb: Double,
    val extractedMb: Double,
)

sealed interface ScannerUiState {
    data object Home : ScannerUiState

    data class Processing(
        val stageLabel: String,
        val progress: Float,
        val elapsedSec: Double,
        val previewBitmap: Bitmap? = null,
    ) : ScannerUiState

    data class Result(val data: ScanSuccessState) : ScannerUiState

    data class Unrecognized(
        val title: String,
        val message: String,
        val previewBitmap: Bitmap? = null,
    ) : ScannerUiState
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ScannerTopBar(
    showBack: Boolean,
    onBack: () -> Unit,
    onOfflineClick: () -> Unit,
    onSettingsClick: () -> Unit,
) {
    val dark = isSystemInDarkTheme()
    val badgeBg = if (dark) ScannerColors.VerifiedGreenContainerDark else ScannerColors.VerifiedGreenContainer
    val badgeFg = if (dark) ScannerColors.VerifiedGreenDark else ScannerColors.VerifiedGreen

    CenterAlignedTopAppBar(
        colors = TopAppBarDefaults.centerAlignedTopAppBarColors(
            containerColor = MaterialTheme.colorScheme.background,
        ),
        navigationIcon = {
            if (showBack) {
                IconButton(onClick = onBack) {
                    Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "Назад")
                }
            } else {
                Surface(
                    onClick = onOfflineClick,
                    shape = RoundedCornerShape(50),
                    color = badgeBg,
                    modifier = Modifier.padding(start = 12.dp),
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Shield,
                            contentDescription = "100% офлайн",
                            tint = badgeFg,
                            modifier = Modifier.size(14.dp),
                        )
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = "Офлайн",
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = badgeFg,
                        )
                    }
                }
            }
        },
        title = {
            Text(
                text = "RussianDocs",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
        },
        actions = {
            Text(
                text = "v${BuildConfig.VERSION_NAME}",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.72f),
                modifier = Modifier.padding(end = 2.dp),
            )
            IconButton(onClick = onSettingsClick) {
                Icon(Icons.Rounded.Tune, contentDescription = "Настройки")
            }
        },
    )
}

@Composable
fun ScanHomeScreen(
    hasCameraPermission: Boolean,
    isCapturing: Boolean,
    cameraController: CameraCaptureController,
    resolvedProfile: ResolvedRuntimeProfile,
    showDemoButton: Boolean,
    showDiagnostics: Boolean = false,
    linkingContext: LinkingContext? = null,
    onCancelLinking: () -> Unit = {},
    onRequestCameraPermission: () -> Unit,
    onPhotoCaptured: (ByteArray) -> Unit,
    onCameraError: (String) -> Unit,
    onPickGallery: () -> Unit,
    onOpenDemoSheet: () -> Unit,
    onOpenSettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val homeContext = LocalContext.current
    var lastPadResult by remember { mutableStateOf<ActivePadResult?>(null) }
    var lastSavedNote by remember { mutableStateOf<String?>(null) }
    var corpusCounts by remember {
        mutableStateOf(
            if (showDiagnostics) {
                PadCorpusCollector.countSamples(PadCorpusCollector.defaultRootDir(homeContext))
            } else {
                PadCorpusCounts(0, 0)
            },
        )
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(horizontal = 16.dp)
            .navigationBarsPadding(),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        if (linkingContext != null) {
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = MaterialTheme.colorScheme.secondaryContainer,
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.secondary.copy(alpha = 0.25f)),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 14.dp, end = 6.dp, top = 8.dp, bottom = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        text = "Добавление стороны: ${DocFormatting.docTitle(linkingContext.baseDocType)} → ${linkingContext.expectedCompanionLabel}",
                        style = MaterialTheme.typography.labelLarge,
                        color = MaterialTheme.colorScheme.onSecondaryContainer,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f),
                    )
                    TextButton(
                        onClick = onCancelLinking,
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                    ) {
                        Text("Отмена", fontWeight = FontWeight.SemiBold)
                    }
                }
            }
        }

        DocumentCameraCard(
            hasCameraPermission = hasCameraPermission,
            isCapturing = isCapturing,
            controller = cameraController,
            onRequestPermission = onRequestCameraPermission,
            onPhotoCaptured = onPhotoCaptured,
            onCameraError = onCameraError,
            showAdminPadTest = showDiagnostics,
            onActivePadResult = {
                lastPadResult = it
                lastSavedNote = null
            },
            onPadSampleSaved = { saved ->
                corpusCounts = saved.counts
                val kind = if (saved.label == PadCorpusCollector.LABEL_GENUINE) "Оригинал" else "Экран"
                lastSavedNote = "Сохранено ($kind, ${saved.jpegBytes / 1024} КБ)"
            },
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f),
        )

        if (showDiagnostics) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedButton(
                    onClick = { cameraController.capturePadSample(PadCorpusCollector.LABEL_GENUINE) },
                    modifier = Modifier
                        .weight(1f)
                        .height(40.dp),
                    shape = RoundedCornerShape(12.dp),
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp),
                ) {
                    Text("+ Оригинал (${corpusCounts.genuine})", style = MaterialTheme.typography.labelMedium)
                }
                OutlinedButton(
                    onClick = { cameraController.capturePadSample(PadCorpusCollector.LABEL_SCREEN) },
                    modifier = Modifier
                        .weight(1f)
                        .height(40.dp),
                    shape = RoundedCornerShape(12.dp),
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp),
                ) {
                    Text("+ Экран (${corpusCounts.screen})", style = MaterialTheme.typography.labelMedium)
                }
            }
        }

        if (showDiagnostics && lastPadResult != null) {
            val padRes = lastPadResult!!
            val darkTheme = isSystemInDarkTheme()
            val (padBg, padFg) = when (padRes.verdict) {
                ActivePadVerdict.GENUINE_LIKELY -> if (darkTheme) {
                    ScannerColors.VerifiedGreenContainerDark to ScannerColors.VerifiedGreenDark
                } else {
                    ScannerColors.VerifiedGreenContainer to ScannerColors.VerifiedGreen
                }
                ActivePadVerdict.SCREEN_SUSPECT ->
                    MaterialTheme.colorScheme.errorContainer to MaterialTheme.colorScheme.onErrorContainer
                ActivePadVerdict.UNCERTAIN, ActivePadVerdict.INCONCLUSIVE ->
                    MaterialTheme.colorScheme.surfaceVariant to MaterialTheme.colorScheme.onSurfaceVariant
            }
            Surface(
                shape = RoundedCornerShape(14.dp),
                color = padBg,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 12.dp, end = 4.dp, top = 6.dp, bottom = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Активный PAD (диагностика): ${activePadVerdictLabel(padRes.verdict)}",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.SemiBold,
                            color = padFg,
                        )
                        Text(
                            text = formatActivePadSummary(padRes),
                            style = MaterialTheme.typography.labelSmall,
                            color = padFg.copy(alpha = 0.88f),
                        )
                        val note = lastSavedNote
                        if (note != null) {
                            Text(
                                text = note,
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.SemiBold,
                                color = padFg,
                            )
                        }
                    }
                    TextButton(
                        onClick = {
                            lastPadResult = null
                            lastSavedNote = null
                        },
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                    ) {
                        Text("×")
                    }
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            FilledTonalButton(
                onClick = onPickGallery,
                modifier = Modifier
                    .weight(1f)
                    .height(52.dp),
                shape = RoundedCornerShape(16.dp),
            ) {
                Icon(Icons.Rounded.PhotoLibrary, contentDescription = null, modifier = Modifier.size(20.dp))
                Spacer(Modifier.width(8.dp))
                Text("Из галереи", fontWeight = FontWeight.SemiBold)
            }

            if (showDemoButton) {
                OutlinedButton(
                    onClick = onOpenDemoSheet,
                    modifier = Modifier
                        .weight(0.85f)
                        .height(52.dp),
                    shape = RoundedCornerShape(16.dp),
                ) {
                    Icon(Icons.Rounded.Badge, contentDescription = null, modifier = Modifier.size(20.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Демо", fontWeight = FontWeight.SemiBold)
                }
            }
        }

        Surface(
            onClick = onOpenSettings,
            shape = RoundedCornerShape(16.dp),
            color = MaterialTheme.colorScheme.surface,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Паспорт · Прописка · Загран · СТС · ВУ · СНИЛС · ИНН",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Spacer(Modifier.height(2.dp))
                    Text(
                        text = String.format(
                            Locale.US,
                            "Профиль: %s (%.1f GB RAM) · без доступа в сеть",
                            resolvedProfile.shortLabel,
                            resolvedProfile.totalRamGb,
                        ),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Spacer(Modifier.width(8.dp))
                Icon(
                    imageVector = Icons.Rounded.Tune,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(18.dp),
                )
            }
        }

        Spacer(Modifier.height(4.dp))
    }
}

@Composable
fun ProcessingScreen(
    state: ScannerUiState.Processing,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        if (state.previewBitmap != null && !state.previewBitmap.isRecycled) {
            Image(
                bitmap = state.previewBitmap.asImageBitmap(),
                contentDescription = "Обрабатываемый документ",
                contentScale = ContentScale.Crop,
                modifier = Modifier
                    .fillMaxWidth(0.78f)
                    .height(180.dp)
                    .clip(RoundedCornerShape(20.dp)),
            )
            Spacer(Modifier.height(24.dp))
        }

        Card(
            shape = RoundedCornerShape(24.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(
                modifier = Modifier.padding(22.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Text(
                    text = "Распознавание на устройстве",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                )
                Spacer(Modifier.height(8.dp))
                Text(
                    text = state.stageLabel,
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(18.dp))
                LinearProgressIndicator(
                    progress = { state.progress.coerceIn(0.05f, 1f) },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(8.dp)
                        .clip(RoundedCornerShape(50)),
                )
                Spacer(Modifier.height(10.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        text = "${(state.progress * 100).toInt()}%",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.primary,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        text = String.format(Locale.US, "%.1f с", state.elapsedSec),
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Spacer(Modifier.height(14.dp))
                OutlinedButton(
                    onClick = onCancel,
                    shape = RoundedCornerShape(12.dp),
                ) {
                    Text("Отмена")
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ResultScreen(
    data: ScanSuccessState,
    showDiagnostics: Boolean,
    onCopyText: (label: String, text: String) -> Unit,
    onEditField: (key: String, currentValue: String) -> Unit,
    onShareAll: (String) -> Unit,
    onNewScan: () -> Unit,
    onAddLinkedSideCamera: () -> Unit = {},
    onAddLinkedSideGallery: () -> Unit = {},
    modifier: Modifier = Modifier,
) {
    val dark = isSystemInDarkTheme()
    val sortedKeys = remember(data.fields) { DocFormatting.sortFieldKeys(data.fields.keys) }
    val presets = remember(data.docType, data.linkedSide?.docType, data.linkedSide?.licenceNumberMatch, data.fields, data.normalizedDates) {
        DocFormatting.buildCopyPresets(
            docType = data.docType,
            fields = data.fields,
            normalizedDates = data.normalizedDates,
            linkedDocType = data.linkedSide?.docType,
            licenceNumberMatch = data.linkedSide?.licenceNumberMatch,
        )
    }
    val qualityChips = remember(data.qualityGate, data.linkedSide?.qualityGate) {
        DocFormatting.buildQualityChips(data.qualityGate, data.linkedSide?.qualityGate)
    }
    val allFormatted = remember(data.docType, data.linkedSide?.docType, data.fields) {
        DocFormatting.buildFormattedText(data.docType, data.fields, data.linkedSide?.docType)
    }
    val companionButtonLabel = remember(data.docType, data.linkedSide) {
        if (data.linkedSide == null) DocFormatting.addCompanionButtonLabel(data.docType) else null
    }
    var showPreview by remember { mutableStateOf(true) }
    var showZoomDialog by remember { mutableStateOf(false) }
    var selectedSideIndex by remember(data.docType, data.linkedSide?.docType) { mutableStateOf(0) }

    val primaryBmp = data.previewBitmap?.takeUnless { it.isRecycled }
    val secondaryBmp = data.linkedSide?.previewBitmap?.takeUnless { it.isRecycled }
    val hasAnyPreview = primaryBmp != null || secondaryBmp != null
    val hasBothPreviews = primaryBmp != null && secondaryBmp != null
    val activePreviewBmp = when {
        selectedSideIndex == 1 && secondaryBmp != null -> secondaryBmp
        primaryBmp != null -> primaryBmp
        else -> secondaryBmp
    }

    val verifiedCount = data.fieldChecks.values.count { it.status == FieldChecks.VERIFIED }
    val mismatchCount = data.fieldChecks.values.count { it.status == FieldChecks.MISMATCH }

    Column(modifier = modifier.fillMaxSize()) {
        LazyColumn(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            // 1. Document header card + collapsible deskewed scan
            item {
                Card(
                    shape = RoundedCornerShape(20.dp),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(modifier = Modifier.padding(16.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = DocFormatting.linkedDocTitle(data.docType, data.linkedSide?.docType),
                                    style = MaterialTheme.typography.titleMedium,
                                    fontWeight = FontWeight.Bold,
                                )
                                Spacer(Modifier.height(2.dp))
                                Text(
                                    text = buildString {
                                        append(String.format(Locale.US, "Уверенность %.0f%% · %.1f с", data.confidence * 100.0, data.runMs / 1000.0))
                                        if (verifiedCount > 0) append(" · проверено: $verifiedCount")
                                        if (mismatchCount > 0) append(" · проверьте: $mismatchCount")
                                    },
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            if (hasAnyPreview) {
                                IconButton(onClick = { showPreview = !showPreview }) {
                                    Icon(
                                        imageVector = if (showPreview) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
                                        contentDescription = if (showPreview) "Скрыть скан" else "Показать скан",
                                    )
                                }
                            }
                        }

                        if (data.linkedSide != null || qualityChips.isNotEmpty() || data.leasingDetected) {
                            Spacer(Modifier.height(10.dp))
                            FlowRow(
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                if (data.linkedSide != null) {
                                    StatusPill(
                                        text = "2 стороны связаны",
                                        ok = true,
                                        dark = dark,
                                    )
                                    when (data.linkedSide.licenceNumberMatch) {
                                        LinkedDocuments.MATCH_MATCHED -> StatusPill(
                                            text = "Номер совпал",
                                            ok = true,
                                            dark = dark,
                                        )
                                        LinkedDocuments.MATCH_MISMATCH -> StatusPill(
                                            text = "Номер не совпал",
                                            ok = false,
                                            dark = dark,
                                        )
                                    }
                                }
                                for (chip in qualityChips) {
                                    StatusPill(
                                        text = chip.label,
                                        ok = chip.ok,
                                        dark = dark,
                                    )
                                }
                                if (data.leasingDetected) {
                                    StatusPill(
                                        text = "Отметка: Лизинг",
                                        ok = false,
                                        dark = dark,
                                    )
                                }
                            }
                        }

                        if (showDiagnostics) {
                            val qDiag = remember(data.qualityGate) {
                                DocFormatting.formatQualityDiagnostics(data.qualityGate)
                            }
                            if (qDiag != null) {
                                Spacer(Modifier.height(6.dp))
                                Text(
                                    text = qDiag,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                        }

                        AnimatedVisibility(visible = showPreview && activePreviewBmp != null) {
                            activePreviewBmp?.let { bmp ->
                                Column {
                                    Spacer(Modifier.height(12.dp))
                                    val linkedSideInfo = data.linkedSide
                                    if (hasBothPreviews && linkedSideInfo != null) {
                                        Row(
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(bottom = 8.dp),
                                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                                        ) {
                                            SideTogglePill(
                                                label = DocFormatting.sideTabLabel(data.docType),
                                                selected = selectedSideIndex == 0,
                                                onClick = { selectedSideIndex = 0 },
                                                modifier = Modifier.weight(1f),
                                            )
                                            SideTogglePill(
                                                label = DocFormatting.sideTabLabel(linkedSideInfo.docType),
                                                selected = selectedSideIndex == 1,
                                                onClick = { selectedSideIndex = 1 },
                                                modifier = Modifier.weight(1f),
                                            )
                                        }
                                    }
                                    Box(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .heightIn(max = 185.dp)
                                            .clip(RoundedCornerShape(14.dp))
                                            .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.65f))
                                            .clickable { showZoomDialog = true },
                                        contentAlignment = Alignment.Center,
                                    ) {
                                        Image(
                                            bitmap = bmp.asImageBitmap(),
                                            contentDescription = "Выровненный документ",
                                            contentScale = ContentScale.Fit,
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .heightIn(max = 185.dp),
                                        )
                                        Surface(
                                            shape = CircleShape,
                                            color = Color.Black.copy(alpha = 0.55f),
                                            modifier = Modifier
                                                .align(Alignment.BottomEnd)
                                                .padding(8.dp)
                                                .size(30.dp),
                                        ) {
                                            Box(contentAlignment = Alignment.Center) {
                                                Icon(
                                                    imageVector = Icons.Rounded.ZoomIn,
                                                    contentDescription = "Увеличить скан",
                                                    tint = Color.White,
                                                    modifier = Modifier.size(18.dp),
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if (showDiagnostics) {
                            Spacer(Modifier.height(10.dp))
                            Text(
                                text = String.format(
                                    Locale.US,
                                    "Диагностика: %.0f ms · PSS %.0f MB · диск %.2f MB (mmap)",
                                    data.runMs,
                                    data.peakPssMb,
                                    data.extractedMb,
                                ),
                                style = MaterialTheme.typography.labelSmall,
                                fontFamily = FontFamily.Monospace,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }
            }

            // 1b. Companion side CTA card
            if (companionButtonLabel != null) {
                item {
                    Surface(
                        shape = RoundedCornerShape(18.dp),
                        color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.55f),
                        border = BorderStroke(1.dp, MaterialTheme.colorScheme.secondary.copy(alpha = 0.2f)),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 12.dp, vertical = 10.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            FilledTonalButton(
                                onClick = onAddLinkedSideCamera,
                                modifier = Modifier.weight(1f),
                                shape = RoundedCornerShape(12.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Add,
                                    contentDescription = null,
                                    modifier = Modifier.size(18.dp),
                                )
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = companionButtonLabel.removePrefix("+ ").trim(),
                                    fontWeight = FontWeight.SemiBold,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                            IconButton(onClick = onAddLinkedSideGallery) {
                                Icon(
                                    imageVector = Icons.Rounded.PhotoLibrary,
                                    contentDescription = "Добавить сторону из галереи",
                                    tint = MaterialTheme.colorScheme.onSecondaryContainer,
                                )
                            }
                        }
                    }
                }
            }

            // 2. Quick copy presets row
            if (presets.isNotEmpty()) {
                item {
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(
                            text = "Быстрое копирование",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(horizontal = 4.dp),
                        )
                        LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            items(presets, key = { it.id }) { preset ->
                                AssistChip(
                                    onClick = { onCopyText(preset.label, preset.text) },
                                    label = { Text(preset.label, fontWeight = FontWeight.Medium) },
                                    leadingIcon = {
                                        Icon(
                                            imageVector = Icons.Rounded.ContentCopy,
                                            contentDescription = null,
                                            modifier = Modifier.size(16.dp),
                                        )
                                    },
                                    shape = RoundedCornerShape(12.dp),
                                )
                            }
                        }
                    }
                }
            }

            // 2b. Registration stamps breakdown (when multiple stamps or deregistrations are present)
            if (data.stamps.isNotEmpty()) {
                item {
                    Text(
                        text = "Штампы регистрации (${data.stamps.size})",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 4.dp, vertical = 2.dp),
                    )
                }
                items(data.stamps, key = { "stamp_${it.index}" }) { stamp ->
                    StampSummaryCard(
                        stamp = stamp,
                        dark = dark,
                        onCopy = { text ->
                            val title = if (stamp.current) "Действующая регистрация" else "Штамп #${stamp.index}"
                            onCopyText(title, text)
                        },
                    )
                }
            }

            // 3. Recognized fields header
            item {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 4.dp, vertical = 2.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "Распознанные поля (${sortedKeys.size})",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Text(
                        text = "Тап — скопировать",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            // 4. Field cards
            items(sortedKeys, key = { it }) { key ->
                val value = data.fields[key].orEmpty()
                val label = DocFormatting.fieldLabel(key, data.docType)
                val verdict = data.fieldChecks[key]
                val verdictInfo = DocFormatting.verdictSummary(verdict, key)
                val normalized = data.normalizedDates[key]?.takeIf { it != value }

                FieldRowCard(
                    label = label,
                    value = value,
                    normalizedHint = normalized,
                    verdictStatus = verdict?.status,
                    verdictBadge = verdictInfo?.first,
                    verdictHint = verdictInfo?.second,
                    isMonospace = key == "MRZ" || key == "VIN" || key == "Licence_number" || key == "Issue_organisation_code" || key == "Reg_organisation_code",
                    isMrzBlock = key == "MRZ",
                    dark = dark,
                    onCopy = { onCopyText(label, value) },
                    onEdit = { onEditField(key, value) },
                )
            }

            item { Spacer(Modifier.height(8.dp)) }
        }

        // Sticky bottom action bar
        Surface(
            color = MaterialTheme.colorScheme.surface,
            tonalElevation = 3.dp,
            shadowElevation = 6.dp,
        ) {
            Column {
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .navigationBarsPadding()
                        .padding(horizontal = 14.dp, vertical = 10.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    OutlinedButton(
                        onClick = onNewScan,
                        shape = RoundedCornerShape(14.dp),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 12.dp),
                    ) {
                        Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("Новый")
                    }

                    Button(
                        onClick = { onCopyText("Все поля", allFormatted) },
                        modifier = Modifier.weight(1f),
                        shape = RoundedCornerShape(14.dp),
                        contentPadding = PaddingValues(vertical = 12.dp),
                    ) {
                        Icon(Icons.Rounded.ContentCopy, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Копировать всё", maxLines = 1, overflow = TextOverflow.Ellipsis)
                    }

                    FilledTonalButton(
                        onClick = { onShareAll(allFormatted) },
                        shape = RoundedCornerShape(14.dp),
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp),
                    ) {
                        Icon(Icons.Rounded.Share, contentDescription = "Поделиться", modifier = Modifier.size(18.dp))
                    }
                }
            }
        }
    }

    if (showZoomDialog && activePreviewBmp != null && !activePreviewBmp.isRecycled) {
        Dialog(
            onDismissRequest = { showZoomDialog = false },
            properties = DialogProperties(usePlatformDefaultWidth = false),
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(alpha = 0.94f))
                    .clickable { showZoomDialog = false }
                    .padding(16.dp),
            ) {
                Image(
                    bitmap = activePreviewBmp.asImageBitmap(),
                    contentDescription = "Скан документа крупно",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize(),
                )
                IconButton(
                    onClick = { showZoomDialog = false },
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(top = 24.dp)
                        .background(Color.White.copy(alpha = 0.16f), CircleShape),
                ) {
                    Icon(Icons.Rounded.Close, contentDescription = "Закрыть", tint = Color.White)
                }
            }
        }
    }
}

@Composable
private fun SideTogglePill(
    label: String,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Surface(
        onClick = onClick,
        shape = RoundedCornerShape(50),
        color = if (selected) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.6f),
        border = if (selected) BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.45f)) else null,
        modifier = modifier,
    ) {
        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
        ) {
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium,
                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                color = if (selected) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun FieldRowCard(
    label: String,
    value: String,
    normalizedHint: String?,
    verdictStatus: String?,
    verdictBadge: String?,
    verdictHint: String?,
    isMonospace: Boolean,
    isMrzBlock: Boolean = false,
    dark: Boolean,
    onCopy: () -> Unit,
    onEdit: () -> Unit,
) {
    val isMismatch = verdictStatus == FieldChecks.MISMATCH
    val borderColor = if (isMismatch) {
        if (dark) ScannerColors.WarningAmberDark.copy(alpha = 0.6f) else ScannerColors.WarningAmber.copy(alpha = 0.45f)
    } else {
        MaterialTheme.colorScheme.outlineVariant
    }

    OutlinedCard(
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.outlinedCardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(1.dp, borderColor),
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onCopy),
    ) {
        if (isMrzBlock) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 14.dp, top = 10.dp, bottom = 12.dp, end = 6.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    FlowRow(
                        modifier = Modifier.weight(1f),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Text(
                            text = label,
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        if (verdictBadge != null) {
                            StatusPill(text = verdictBadge, ok = verdictStatus == FieldChecks.VERIFIED, dark = dark)
                        }
                    }
                    IconButton(onClick = onEdit) {
                        Icon(
                            imageVector = Icons.Rounded.Edit,
                            contentDescription = "Исправить",
                            tint = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.size(18.dp),
                        )
                    }
                    IconButton(onClick = onCopy) {
                        Icon(
                            imageVector = Icons.Rounded.ContentCopy,
                            contentDescription = "Копировать",
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(18.dp),
                        )
                    }
                }
                Surface(
                    shape = RoundedCornerShape(10.dp),
                    color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(end = 8.dp),
                ) {
                    Text(
                        text = value.ifBlank { "—" },
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Medium,
                        softWrap = false,
                        color = MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier
                            .horizontalScroll(rememberScrollState())
                            .padding(horizontal = 10.dp, vertical = 8.dp),
                    )
                }
                if (verdictHint != null) {
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = verdictHint,
                        style = MaterialTheme.typography.bodySmall,
                        color = if (dark) ScannerColors.WarningAmberDark else ScannerColors.WarningAmber,
                    )
                }
            }
        } else {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 14.dp, top = 12.dp, bottom = 12.dp, end = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Text(
                            text = label,
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        if (verdictBadge != null) {
                            val isOk = verdictStatus == FieldChecks.VERIFIED
                            StatusPill(text = verdictBadge, ok = isOk, dark = dark)
                        }
                    }
                    Spacer(Modifier.height(4.dp))
                    Text(
                        text = value.ifBlank { "—" },
                        style = MaterialTheme.typography.bodyLarge,
                        fontWeight = FontWeight.Medium,
                        fontFamily = if (isMonospace) FontFamily.Monospace else FontFamily.Default,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    if (normalizedHint != null) {
                        Spacer(Modifier.height(2.dp))
                        Text(
                            text = "Дата: $normalizedHint",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.primary,
                        )
                    }
                    if (verdictHint != null) {
                        Spacer(Modifier.height(3.dp))
                        Text(
                            text = verdictHint,
                            style = MaterialTheme.typography.bodySmall,
                            color = if (dark) ScannerColors.WarningAmberDark else ScannerColors.WarningAmber,
                        )
                    }
                }

                IconButton(onClick = onEdit) {
                    Icon(
                        imageVector = Icons.Rounded.Edit,
                        contentDescription = "Исправить",
                        tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.size(18.dp),
                    )
                }
                IconButton(onClick = onCopy) {
                    Icon(
                        imageVector = Icons.Rounded.ContentCopy,
                        contentDescription = "Копировать",
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(18.dp),
                    )
                }
            }
        }
    }
}

@Composable
private fun StampSummaryCard(
    stamp: ReadStampEntry,
    dark: Boolean,
    onCopy: (String) -> Unit,
) {
    val badgeText = when {
        stamp.current -> "Действующая регистрация"
        stamp.kind == "deregistered" -> stamp.cancels?.let { "Снят с учёта (отменяет #$it)" } ?: "Снят с учёта"
        stamp.kind == "registered" -> "Регистрация (архив)"
        else -> "Штамп #${stamp.index}"
    }
    val isCurrentOrReg = stamp.current || stamp.kind == "registered"
    val fullText = buildString {
        stamp.fields["date"]?.let { appendLine("Дата: $it") }
        stamp.fields["addr_line"]?.let { appendLine("Адрес: ${it.replace('\n', ' ')}") }
        val details = listOfNotNull(
            stamp.fields["house"]?.let { "д. $it" },
            stamp.fields["korp"]?.let { "корп. $it" },
            stamp.fields["flat"]?.let { "кв. $it" },
        ).joinToString(", ")
        if (details.isNotEmpty()) appendLine(details)
        stamp.fields["code"]?.let { appendLine("Код подразделения: $it") }
        stamp.fields["issuer_line"]?.let { appendLine("Орган: ${it.replace('\n', ' ')}") }
    }.trim()

    OutlinedCard(
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.outlinedCardColors(containerColor = MaterialTheme.colorScheme.surface),
        border = BorderStroke(
            width = if (stamp.current) 1.5.dp else 1.dp,
            color = if (stamp.current) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant,
        ),
        modifier = Modifier
            .fillMaxWidth()
            .clickable { if (fullText.isNotEmpty()) onCopy(fullText) },
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                StatusPill(text = badgeText, ok = isCurrentOrReg, dark = dark)
                Icon(
                    imageVector = Icons.Rounded.ContentCopy,
                    contentDescription = "Копировать штамп",
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(18.dp),
                )
            }
            if (fullText.isNotEmpty()) {
                Spacer(Modifier.height(2.dp))
                Text(
                    text = fullText,
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurface,
                )
            } else {
                Text(
                    text = "Текст штампа не удалось прочитать",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun StatusPill(text: String, ok: Boolean, dark: Boolean) {
    val bg = when {
        ok && dark -> ScannerColors.VerifiedGreenContainerDark
        ok -> ScannerColors.VerifiedGreenContainer
        dark -> ScannerColors.WarningAmberContainerDark
        else -> ScannerColors.WarningAmberContainer
    }
    val fg = when {
        ok && dark -> ScannerColors.VerifiedGreenDark
        ok -> ScannerColors.VerifiedGreen
        dark -> ScannerColors.WarningAmberDark
        else -> ScannerColors.WarningAmber
    }
    Surface(
        shape = RoundedCornerShape(50),
        color = bg,
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(
                imageVector = if (ok) Icons.Rounded.CheckCircle else Icons.Rounded.WarningAmber,
                contentDescription = null,
                tint = fg,
                modifier = Modifier.size(13.dp),
            )
            Spacer(Modifier.width(4.dp))
            Text(
                text = text,
                style = MaterialTheme.typography.labelSmall,
                color = fg,
                fontWeight = FontWeight.Medium,
            )
        }
    }
}

@Composable
fun UnrecognizedScreen(
    state: ScannerUiState.Unrecognized,
    onRetry: () -> Unit,
    onPickGallery: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Surface(
            shape = CircleShape,
            color = MaterialTheme.colorScheme.errorContainer,
            modifier = Modifier.size(64.dp),
        ) {
            Box(contentAlignment = Alignment.Center) {
                Icon(
                    imageVector = Icons.Rounded.ErrorOutline,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.error,
                    modifier = Modifier.size(34.dp),
                )
            }
        }
        Spacer(Modifier.height(16.dp))
        Text(
            text = state.title,
            style = MaterialTheme.typography.titleLarge,
            fontWeight = FontWeight.Bold,
        )
        Spacer(Modifier.height(8.dp))
        Text(
            text = state.message,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        if (state.previewBitmap != null && !state.previewBitmap.isRecycled) {
            Spacer(Modifier.height(16.dp))
            Image(
                bitmap = state.previewBitmap.asImageBitmap(),
                contentDescription = null,
                contentScale = ContentScale.Fit,
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 180.dp)
                    .clip(RoundedCornerShape(16.dp)),
            )
        }
        Spacer(Modifier.height(22.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Button(
                onClick = onRetry,
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(14.dp),
            ) {
                Text("Переснять")
            }
            FilledTonalButton(
                onClick = onPickGallery,
                modifier = Modifier.weight(1f),
                shape = RoundedCornerShape(14.dp),
            ) {
                Text("Из галереи")
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DemoPickerSheet(
    onSelect: (DemoDocument) -> Unit,
    onDismiss: () -> Unit,
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = sheetState) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .navigationBarsPadding()
                .padding(start = 16.dp, end = 16.dp, top = 4.dp, bottom = 24.dp),
        ) {
            Text(
                text = "Демо-документы (синтетика)",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
            )
            Text(
                text = "Вымышленные образцы для проверки распознавания офлайн",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
            )
            Spacer(Modifier.height(8.dp))
            for (doc in DocFormatting.DEMO_DOCUMENTS) {
                ListItem(
                    headlineContent = { Text(doc.title, fontWeight = FontWeight.SemiBold) },
                    supportingContent = { Text(doc.subtitle) },
                    leadingContent = {
                        Icon(
                            imageVector = Icons.Rounded.Description,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                        )
                    },
                    modifier = Modifier
                        .clip(RoundedCornerShape(14.dp))
                        .clickable {
                            onDismiss()
                            onSelect(doc)
                        },
                )
            }
            Spacer(Modifier.height(12.dp))
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsSheet(
    selectedProfile: PerformanceProfile,
    resolvedProfile: ResolvedRuntimeProfile,
    showDiagnostics: Boolean,
    onSelectProfile: (PerformanceProfile) -> Unit,
    onToggleDiagnostics: (Boolean) -> Unit,
    onDismiss: () -> Unit,
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = sheetState) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .navigationBarsPadding()
                .padding(start = 16.dp, end = 16.dp, top = 4.dp, bottom = 28.dp),
        ) {
            Text(
                text = "Настройки движка",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
            )
            Text(
                text = String.format(
                    Locale.US,
                    "ОЗУ устройства: %.1f GB · сейчас активно: %s",
                    resolvedProfile.totalRamGb,
                    resolvedProfile.shortLabel,
                ),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
            )
            Spacer(Modifier.height(8.dp))

            val options = listOf(
                Triple(PerformanceProfile.AUTO, "Авто (рекомендуется)", "Подбирает баланс скорости и памяти под ОЗУ телефона"),
                Triple(PerformanceProfile.LOW_RAM, "Экономный RAM", "Пошаговая выгрузка моделей на CPU (~560 MB пик)"),
                Triple(PerformanceProfile.BALANCED, "Сбалансированный · XNNPACK", "Пошаговая выгрузка + ускорение детекторов (~720 MB пик)"),
                Triple(PerformanceProfile.FAST, "Быстрый · XNNPACK", "Держит модели в памяти для серии сканов (для 8+ GB RAM)"),
            )
            for ((profile, title, desc) in options) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(12.dp))
                        .clickable { onSelectProfile(profile) }
                        .padding(horizontal = 8.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    RadioButton(
                        selected = selectedProfile == profile,
                        onClick = { onSelectProfile(profile) },
                    )
                    Spacer(Modifier.width(8.dp))
                    Column {
                        Text(title, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold)
                        Text(desc, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
            }

            HorizontalDivider(modifier = Modifier.padding(vertical = 8.dp))

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 8.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text("Показывать диагностику", style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                    Text(
                        "Время инференса и потребление PSS в карточке результата",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(checked = showDiagnostics, onCheckedChange = onToggleDiagnostics)
            }
            Spacer(Modifier.height(12.dp))
        }
    }
}

@Composable
fun PrivacyInfoDialog(onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        icon = { Icon(Icons.Rounded.VerifiedUser, contentDescription = null) },
        title = { Text("100% офлайн-обработка") },
        text = {
            Text(
                "• У приложения нет разрешения INTERNET — данные технически не могут быть отправлены в сеть.\n" +
                    "• Все модели работают локально прямо на телефоне.\n" +
                    "• Буферы изображений очищаются в памяти сразу после распознавания.\n" +
                    "• Включён запрет скриншотов (FLAG_SECURE), а скопированные поля помечаются как чувствительные в буфере обмена.",
            )
        },
        confirmButton = {
            TextButton(onClick = onDismiss) { Text("Понятно") }
        },
    )
}

@Composable
fun EditFieldDialog(
    label: String,
    initialValue: String,
    onSave: (String) -> Unit,
    onDismiss: () -> Unit,
) {
    var text by remember(initialValue) { mutableStateOf(initialValue) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Изменить: $label") },
        text = {
            OutlinedTextField(
                value = text,
                onValueChange = { text = it },
                modifier = Modifier.fillMaxWidth(),
                singleLine = false,
                maxLines = 4,
            )
        },
        confirmButton = {
            Button(onClick = { onSave(text) }) { Text("Сохранить") }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) { Text("Отмена") }
        },
    )
}
