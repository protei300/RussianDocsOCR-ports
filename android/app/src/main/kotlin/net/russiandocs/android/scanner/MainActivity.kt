package net.russiandocs.android.scanner

import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PersistableBundle
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import net.russiandocs.android.engine.AndroidAssetsSetup
import net.russiandocs.android.engine.AndroidRuntimeConfig
import net.russiandocs.android.engine.MemorySnapshot
import net.russiandocs.android.engine.SessionPolicy
import net.russiandocs.android.engine.XnnpackMode
import net.russiandocs.docproc.NativeLibraries
import net.russiandocs.docproc.imaging.Io
import net.russiandocs.docproc.pipeline.Device
import net.russiandocs.docproc.pipeline.OcrTier
import net.russiandocs.docproc.pipeline.Recognizer
import net.russiandocs.docproc.pipeline.RunOptions
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var statusView: TextView
    private lateinit var fieldsContainer: LinearLayout
    private lateinit var cbXnnpack: CheckBox
    private lateinit var cbPageReg: CheckBox
    private var recognizer: Recognizer? = null
    private var recognizerKey: String = ""
    private var lastOcrText: String = ""

    private val pickImageLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri != null) {
            recognizeUri(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.setFlags(
            WindowManager.LayoutParams.FLAG_SECURE,
            WindowManager.LayoutParams.FLAG_SECURE,
        )

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val pad = (16 * resources.displayMetrics.density).toInt()
            setPadding(pad, pad, pad, pad)
        }

        val title = TextView(this).apply {
            text = "RussianDocsOCR Offline Spike (0 INTERNET)"
            textSize = 18f
        }
        root.addView(title)

        cbXnnpack = CheckBox(this).apply {
            text = "XNNPACK (detectors only)"
            isChecked = false
        }
        cbPageReg = CheckBox(this).apply {
            text = "PageRegistrar (SIFT + LSD)"
            isChecked = true
        }
        root.addView(cbXnnpack)
        root.addView(cbPageReg)

        val btnRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val btnPick = Button(this).apply {
            text = "Выбрать фото"
            setOnClickListener { pickImageLauncher.launch(arrayOf("image/*")) }
        }
        val btnShare = Button(this).apply {
            text = "Поделиться"
            setOnClickListener {
                if (lastOcrText.isNotEmpty()) {
                    val intent = Intent(Intent.ACTION_SEND).apply {
                        type = "text/plain"
                        putExtra(Intent.EXTRA_TEXT, lastOcrText)
                    }
                    startActivity(Intent.createChooser(intent, "Отправить реквизиты"))
                }
            }
        }
        val btnClear = Button(this).apply {
            text = "Очистить"
            setOnClickListener {
                lastOcrText = ""
                fieldsContainer.removeAllViews()
                statusView.text = "Очищено. Данные не сохраняются."
            }
        }
        btnRow.addView(btnPick)
        btnRow.addView(btnShare)
        btnRow.addView(btnClear)
        root.addView(btnRow)

        statusView = TextView(this).apply {
            text = "Готово к работе офлайн. Выберите изображение документа."
            textSize = 13f
        }
        root.addView(statusView)

        fieldsContainer = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val scroll = ScrollView(this).apply { addView(fieldsContainer) }
        root.addView(scroll, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            0,
            1f,
        ))

        setContentView(root)
    }

    private fun recognizeUri(uri: Uri) {
        statusView.text = "Инициализация и распознавание..."
        fieldsContainer.removeAllViews()
        val wantXnnpack = cbXnnpack.isChecked
        val wantPageReg = cbPageReg.isChecked

        lifecycleScope.launch {
            val resultText = withContext(Dispatchers.Default) {
                runCatching {
                    val tTotal0 = System.nanoTime()
                    NativeLibraries.load()
                    val setup = AndroidAssetsSetup.prepare(applicationContext, useMmap = true)
                    val memBefore = MemorySnapshot.capture()

                    val desiredKey = "xnn=$wantXnnpack|pr=$wantPageReg"
                    val rec = if (recognizer != null && recognizerKey == desiredKey) {
                        recognizer!!
                    } else {
                        recognizer?.close()
                        AndroidRuntimeConfig.resetMetrics()
                        AndroidRuntimeConfig.xnnpackMode =
                            if (wantXnnpack) XnnpackMode.DETECTORS_ONLY else XnnpackMode.OFF
                        AndroidRuntimeConfig.disableCpuMemArena = true
                        Recognizer(
                            device = Device.CPU,
                            intraOpThreads = 2,
                            ocrTier = OcrTier.ACCURATE,
                            detectDocuments = true,
                            sessionPolicy = SessionPolicy.STAGED,
                            enablePageRegistration = wantPageReg,
                            sequentialQuality = true,
                        ).also {
                            recognizer = it
                            recognizerKey = desiredKey
                        }
                    }

                    val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() }
                        ?: error("Не удалось прочитать файл")
                    val img = Io.decodeRgb(bytes)
                    bytes.fill(0)
                    try {
                        val tRun0 = System.nanoTime()
                        rec.run(img, RunOptions(imgSize = 1500, docconf = 0.5, wipeImages = true)).use { res ->
                            val runMs = (System.nanoTime() - tRun0) / 1e6
                            val totalMs = (System.nanoTime() - tTotal0) / 1e6
                            val memAfter = MemorySnapshot.capture()
                            val fields = res.ocr.entries.map { it.key to it.value }
                            Triple(
                                String.format(
                                    Locale.US,
                                    "Тип: %s (conf=%.2f, ang=%d) | run=%.0f ms (total=%.0f ms)\n" +
                                        "PSS: %.1f -> %.1f MB (native=%.1f MB) | disk=%.2f MB (mmap)",
                                    res.docType,
                                    res.docConfidence,
                                    res.angle,
                                    runMs,
                                    totalMs,
                                    memBefore.totalPssMb,
                                    memAfter.totalPssMb,
                                    memAfter.nativePssMb,
                                    setup.extractedBytes / (1024.0 * 1024.0),
                                ),
                                fields,
                                null as Throwable?,
                            )
                        }
                    } finally {
                        img.zeroAndClose()
                    }
                }.getOrElse { err ->
                    Triple("Ошибка: ${err.message}", emptyList(), err)
                }
            }

            statusView.text = resultText.first
            val fields = resultText.second
            lastOcrText = fields.joinToString("\n") { "${it.first}: ${it.second}" }
            fieldsContainer.removeAllViews()
            for ((k, v) in fields) {
                val row = LinearLayout(this@MainActivity).apply {
                    orientation = LinearLayout.HORIZONTAL
                    setPadding(0, 8, 0, 8)
                }
                val tv = TextView(this@MainActivity).apply {
                    text = "$k:\n$v"
                    textSize = 14f
                }
                val btnCopy = Button(this@MainActivity).apply {
                    text = "Копировать"
                    setOnClickListener { copySensitive(k, v) }
                }
                row.addView(tv, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
                row.addView(btnCopy)
                fieldsContainer.addView(row)
            }
        }
    }

    private fun copySensitive(label: String, value: String) {
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        val clip = ClipData.newPlainText(label, value)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            clip.description.extras = PersistableBundle().apply {
                putBoolean(ClipDescription.EXTRA_IS_SENSITIVE, true)
            }
        }
        cm.setPrimaryClip(clip)
        Toast.makeText(this, "Скопировано: $label", Toast.LENGTH_SHORT).show()
    }

    override fun onDestroy() {
        recognizer?.close()
        recognizer = null
        super.onDestroy()
    }
}
