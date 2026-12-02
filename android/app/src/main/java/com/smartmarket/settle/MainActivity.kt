package com.smartmarket.settle

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.util.concurrent.Executors
import kotlin.math.max

class MainActivity : AppCompatActivity() {

    private lateinit var preview: PreviewView
    private lateinit var resultImage: ImageView
    private lateinit var status: TextView
    private lateinit var resultText: TextView
    private lateinit var btnShoot: Button
    private lateinit var btnGallery: Button
    private lateinit var btnRescan: Button
    private lateinit var btnSample: Button
    private lateinit var swRealtime: Switch
    private lateinit var btnLoop: Button
    private lateinit var btnGrow: Button
    private lateinit var pendingText: TextView
    private lateinit var pendingBar: View
    private lateinit var btnConfirm: Button
    private lateinit var btnConfirmAll: Button
    private lateinit var btnDrop: Button

    private var imageCapture: ImageCapture? = null
    private var analysis: ImageAnalysis? = null
    private val io = Executors.newSingleThreadExecutor()
    private lateinit var store: SampleStore
    private var engine: RecognitionEngine? = null
    private var busy = false

    // 实时状态
    @Volatile private var realtimeOn = false
    @Volatile private var loopOn = false
    @Volatile private var lastFrameTs = 0L
    private var frameCount = 0
    private var lastFrame: Bitmap? = null
    private var lastHits: List<Hit> = emptyList()
    private var pendingImg: String? = null

    private data class Track(
        var skuId: String, var box: RectF, var last: Long, var seen: Int,
        var added: Boolean, var name: String, var price: Double, var best: Float
    )

    private val tracks = ArrayList<Track>()
    private val cartCount = LinkedHashMap<String, Int>()
    private val cartSku = HashMap<String, Sku>()

    /** 待确认：识别已经稳定，但还没记账——必须人点“确认入单”才进购物车 */
    private data class Pending(val skuId: String, val name: String, val price: Double, var count: Int, val score: Float)

    private val pending = ArrayList<Pending>()

    private val galleryLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) loadFromUri(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        // 调试/批量评测入口：am start ... --es img /sdcard/.../x.jpg
        pendingImg = intent?.getStringExtra("img")

        preview = findViewById(R.id.preview)
        resultImage = findViewById(R.id.resultImage)
        status = findViewById(R.id.status)
        resultText = findViewById(R.id.resultText)
        btnShoot = findViewById(R.id.btnShoot)
        btnGallery = findViewById(R.id.btnGallery)
        btnRescan = findViewById(R.id.btnRescan)
        btnSample = findViewById(R.id.btnSample)
        swRealtime = findViewById(R.id.swRealtime)
        btnLoop = findViewById(R.id.btnLoop)
        btnGrow = findViewById(R.id.btnGrow)
        pendingText = findViewById(R.id.pendingText)
        pendingBar = findViewById(R.id.pendingBar)
        btnConfirm = findViewById(R.id.btnConfirm)
        btnConfirmAll = findViewById(R.id.btnConfirmAll)
        btnDrop = findViewById(R.id.btnDrop)

        btnConfirm.setOnClickListener { pickPending() }
        btnConfirmAll.setOnClickListener { commitPending(pending.toList()) }
        btnDrop.setOnClickListener {
            pending.clear()
            renderPending()
            renderCart()
            Toast.makeText(this, "已清空待确认，不计账", Toast.LENGTH_SHORT).show()
        }

        btnShoot.setOnClickListener { takePhoto() }
        btnGallery.setOnClickListener { galleryLauncher.launch("image/*") }
        btnRescan.setOnClickListener { resetView() }
        btnSample.setOnClickListener { runSample() }
        btnGrow.setOnClickListener { grabSample() }
        btnLoop.setOnClickListener { toggleLoop() }
        swRealtime.setOnCheckedChangeListener { _, checked ->
            realtimeOn = checked
            if (checked) {
                tracks.clear(); cartCount.clear(); cartSku.clear(); frameCount = 0
                pending.clear(); renderPending(); renderCart()
                status.text = "实时识别已开：商品放进画面，稳定 3 帧进“待确认”，点确认才记账"
            } else {
                status.text = "实时识别已关"
            }
        }
        btnShoot.isEnabled = false

        status.text = "正在加载样本库与模型（首次会导入 224 条特征）…"
        io.execute {
            val t0 = System.currentTimeMillis()
            store = SampleStore.get(applicationContext)
            store.ensureLoaded()
            val e = RecognitionEngine(applicationContext, store)
            e.rebuildHead()          // 用现有样本训“同分决胜头”，约 1~2 秒，不阻塞识别
            val ms = System.currentTimeMillis() - t0
            runOnUiThread {
                engine = e
                btnShoot.isEnabled = true
                status.text = "就绪：${e.skus.size} 个商品 / 样本库 ${store.rowCount} 条" +
                    "（资产 ${if (store.importedFromAssets) "224 已导入" else "沿用"}），加载 ${ms}ms"
                renderCart()
                pendingImg?.let { path ->
                    pendingImg = null
                    status.text = "外部图片模式：$path"
                    io.execute {
                        val bmp = if (path.startsWith("asset:")) {
                            assets.open(path.removePrefix("asset:")).use { BitmapFactory.decodeStream(it) }
                        } else {
                            BitmapFactory.decodeFile(path)
                        }
                        if (bmp == null) runOnUiThread { status.text = "图片解码失败：$path" } else run(bmp)
                    }
                }
            }
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), 10)
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 10 && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            status.text = "没有相机权限，可以用“相册选图”或“实时识别+样图循环”测试"
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val previewUseCase = Preview.Builder().build().also {
                it.setSurfaceProvider(preview.surfaceProvider)
            }
            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()
            analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { it.setAnalyzer(io) { img -> onFrame(img) } }
            try {
                provider.unbindAll()
                provider.bindToLifecycle(
                    this, CameraSelector.DEFAULT_BACK_CAMERA,
                    previewUseCase, imageCapture, analysis
                )
            } catch (e: Exception) {
                status.text = "相机启动失败：${e.message}（仍可用样图循环测试实时链路）"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /** 摄像头连续帧：只在实时模式下、且距上一帧 ≥1.2s 才处理，其余直接丢弃 */
    private fun onFrame(img: ImageProxy) {
        if (!realtimeOn) { img.close(); return }
        val now = System.currentTimeMillis()
        if (now - lastFrameTs < 1200) { img.close(); return }
        lastFrameTs = now
        val bmp = try { img.toBitmap() } catch (e: Exception) { null } finally { img.close() }
        if (bmp == null) return
        processRealtimeFrame(bmp)
    }

    /** 一张实时帧：识别 → 轨迹去重 → 稳定件进"待确认"（不再自动记账）→ 画面框与列表 */
    private fun processRealtimeFrame(bmp: Bitmap) {
        val e = engine ?: return
        val (hits, ms) = e.recognizeRealtime(bmp)
        frameCount++
        val confirmed = updateTracks(hits)
        val drawn = drawBoxesOn(bmp, tracks, hits)
        // 待确认列表只在主线程改，避免识别线程和确认按钮并发改同一个 List
        runOnUiThread {
            for (t in confirmed) addPendingLocked(t)
            lastFrame = bmp
            lastHits = hits
            resultImage.setImageBitmap(drawn)
            resultImage.visibility = View.VISIBLE
            status.text = "实时第 $frameCount 帧：${hits.size} 件 / 待确认 ${pending.sumOf { it.count }} 件" +
                " / 已记 ${cartCount.values.sum()} 件 / ${ms}ms"
            renderPending()
            renderCart()
        }
    }

    /** 识别稳定的商品先进待确认区，人点确认才记账（必须在主线程调用） */
    private fun addPendingLocked(t: Track) {
        val old = pending.firstOrNull { it.skuId == t.skuId }
        if (old != null) {
            old.count += 1
        } else {
            pending.add(Pending(t.skuId, t.name, t.price, 1, t.best))
        }
    }

    /**
     * 轨迹：**只看框的位置重叠**（IoU≥0.45），不再要求前后帧 SKU 相同。
     * 商品在同一位置连续拍到时，识别偶尔会抖成别的 SKU；按 SKU 分组会把它当成两件重复入单。
     * 现在一件商品只有一条轨迹，轨迹里保留"分数最高的一帧"作为证据，连续看到 3 帧且有至少一次命中就确认。
     */
    private fun updateTracks(hits: List<Hit>): List<Track> {
        val now = System.currentTimeMillis()
        tracks.removeAll { now - it.last > 8000 }
        val fresh = ArrayList<Track>()
        for (h in hits) {
            var best: Track? = null
            var bestIou = 0.45f
            for (t in tracks) {
                val iou = iou(t.box, h.box)
                if (iou > bestIou) { bestIou = iou; best = t }
            }
            if (best != null) {
                best.box = h.box
                best.last = now
                best.seen += 1
                if (h.matched && h.score > best.best) {
                    best.best = h.score
                    best.skuId = h.sku.id
                    best.name = h.sku.name
                    best.price = h.sku.price
                }
                if (!best.added && best.seen >= 3 && best.best > 0f) { best.added = true; fresh.add(best) }
            } else {
                val t = Track(h.sku.id, RectF(h.box), now, 1, false, h.sku.name, h.sku.price,
                    if (h.matched) h.score else 0f)
                tracks.add(t)
            }
        }
        return fresh
    }

    private fun iou(a: RectF, b: RectF): Float {
        val x1 = max(a.left, b.left); val y1 = max(a.top, b.top)
        val x2 = kotlin.math.min(a.right, b.right); val y2 = kotlin.math.min(a.bottom, b.bottom)
        val ia = max(0f, x2 - x1) * max(0f, y2 - y1)
        val ua = a.width() * a.height() + b.width() * b.height() - ia
        return if (ua <= 0f) 0f else ia / ua
    }

    private fun drawBoxesOn(src: Bitmap, ts: List<Track>, hits: List<Hit>): Bitmap {
        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val c = Canvas(out)
        val stroke = max(3f, out.width / 240f)
        val p = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = stroke }
        val tp = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            textSize = max(20f, out.width / 34f); color = Color.WHITE
        }
        for (t in ts) {
            p.color = if (t.added) Color.rgb(241, 196, 15) else Color.rgb(149, 165, 166)
            c.drawRect(t.box, p)
            c.drawText(if (t.added) "待确认" else "…${t.seen}", t.box.left + stroke * 2, max(tp.textSize, t.box.top + tp.textSize), tp)
        }
        for (h in hits) {
            if (!h.matched) {
                p.color = Color.rgb(231, 76, 60)
                c.drawRect(h.box, p)
                c.drawText("?", h.box.left + stroke * 2, max(tp.textSize, h.box.bottom - stroke), tp)
            }
        }
        return out
    }

    private fun renderCart() {
        val sb = StringBuilder()
        val (n, sum) = if (::store.isInitialized) store.todaySummary() else Pair(0, 0.0)
        sb.append("今日已记：$n 件  ¥%.2f\n".format(sum))
        if (cartCount.isEmpty()) {
            sb.append("购物车空：把商品放进画面，稳定 3 帧进待确认，点“确认入单”才记账\n")
        } else {
            var i = 0
            for ((id, cnt) in cartCount) {
                val sku = cartSku[id] ?: continue
                i++
                sb.append("%d. %s ×%d  ¥%.2f\n".format(i, sku.name, cnt, sku.price * cnt))
            }
            val total = cartCount.entries.sumOf { (id, c) -> (cartSku[id]?.price ?: 0.0) * c }
            sb.append("合计 ¥%.2f ｜ 样本库 %d 条\n".format(total, if (::store.isInitialized) store.rowCount else 0))
        }
        resultText.text = sb.toString()
    }

    /** 待确认区：识别到了但还没记账的那几件 */
    private fun renderPending() {
        if (pending.isEmpty()) {
            pendingText.visibility = View.GONE
            pendingBar.visibility = View.GONE
            return
        }
        val sb = StringBuilder()
        val n = pending.sumOf { it.count }
        val money = pending.sumOf { it.price * it.count }
        sb.append("待确认 $n 件  ¥%.2f（确认后才计入今日）\n".format(money))
        var i = 0
        for (p in pending) {
            i++
            sb.append("%d. %s ×%d  ¥%.2f  %.2f\n".format(i, p.name, p.count, p.price * p.count, p.score))
        }
        pendingText.text = sb.toString().trimEnd()
        pendingText.visibility = View.VISIBLE
        pendingBar.visibility = View.VISIBLE
    }

    /** 逐条/多选确认：弹一个带勾选的清单，勾上的才记账 */
    private fun pickPending() {
        if (pending.isEmpty()) {
            Toast.makeText(this, "没有待确认的商品", Toast.LENGTH_SHORT).show()
            return
        }
        val labels = pending.map {
            "%s ×%d  ¥%.2f  (%.2f)".format(it.name, it.count, it.price * it.count, it.score)
        }.toTypedArray()
        val checked = BooleanArray(pending.size) { true }
        AlertDialog.Builder(this)
            .setTitle("勾选要计入今日的商品")
            .setMultiChoiceItems(labels, checked) { _, which, isChecked -> checked[which] = isChecked }
            .setPositiveButton("计入") { _, _ ->
                commitPending(pending.filterIndexed { i, _ -> checked[i] })
            }
            .setNeutralButton("全部清空") { _, _ ->
                pending.clear(); renderPending(); renderCart()
            }
            .setNegativeButton("取消", null)
            .show()
    }

    /** 真正记账：写记录 + 进购物车 + 从待确认里移除 */
    private fun commitPending(items: List<Pending>) {
        if (items.isEmpty()) {
            pending.clear(); renderPending(); renderCart(); return
        }
        for (p in items) {
            for (k in 0 until p.count) store.addRecord(p.skuId, p.name, p.price, 0f, "realtime")
            cartSku[p.skuId] = Sku(p.skuId, p.name, p.price, "")
            cartCount[p.skuId] = (cartCount[p.skuId] ?: 0) + p.count
        }
        pending.removeAll { p -> items.any { it.skuId == p.skuId } }
        renderPending()
        renderCart()
        Toast.makeText(this, "已计入 ${items.sumOf { it.count }} 件", Toast.LENGTH_SHORT).show()
    }

    // ---------------- 采集样本（把当前这件记进本地库） ----------------

    private fun grabSample() {
        val e = engine ?: return
        val bmp = lastFrame
        val hits = lastHits
        if (bmp == null || hits.isEmpty()) {
            Toast.makeText(this, "先让画面里出现商品（实时识别开或点样图自检）", Toast.LENGTH_SHORT).show()
            return
        }
        val top = hits.maxByOrNull { it.score } ?: return
        // 把当前分数最高的那件排到第一位：默认就选它，少了在 28 个 SKU 里翻找
        val ordered = e.skus.sortedByDescending { it.id == top.sku.id }
        val names = ordered.map { "${it.id} ${it.name} ¥${it.price}" }
        AlertDialog.Builder(this)
            .setTitle("把这件样本记到哪个 SKU？（当前最高分 %.2f → %s）".format(top.score, top.sku.name))
            .setItems(names.toTypedArray()) { _, which ->
                val sku = ordered[which]
                val box = RectF(top.box)
                status.text = "正在提取特征并入库…"
                io.execute {
                    try {
                        val crop = e.cropOf(bmp, box)
                        val vec = e.embedOf(crop)
                        val dir = File(filesDir, "samples").apply { mkdirs() }
                        val f = File(dir, "${sku.id}_${System.currentTimeMillis()}.jpg")
                        FileOutputStream(f).use { crop.compress(Bitmap.CompressFormat.JPEG, 90, it) }
                        val r = store.addSample(sku.id, vec, f.absolutePath)
                        if (r.status != "added" && r.status != "replaced") f.delete()
                        if (r.status == "added" || r.status == "replaced") e.rebuildHead()
                        runOnUiThread {
                            val per = store.samplesOf(sku.id)
                            when (r.status) {
                                "duplicate" -> {
                                    Toast.makeText(this, "这个角度已经有了（相似度 %.2f），换个角度再拍".format(r.sim), Toast.LENGTH_LONG).show()
                                    status.text = "未入库：${sku.name} 已有同角度样本，现 $per 条"
                                }
                                "conflict" -> {
                                    Toast.makeText(this, "这张更像 ${r.conflictSku}（%.2f），疑似点错商品，未入库".format(r.sim), Toast.LENGTH_LONG).show()
                                    status.text = "未入库：与 ${r.conflictSku} 太像，请确认选对 SKU"
                                }
                                "replaced" -> {
                                    Toast.makeText(this, "该商品已满 ${SampleStore.CAP_PER_SKU} 条，用这张替换了最重复的一张", Toast.LENGTH_LONG).show()
                                    status.text = "已替换旧样本：${sku.name}，仍 $per 条（总数 ${r.total}）"
                                }
                                else -> {
                                    status.text = "已入样本库：${sku.name}，该 SKU $per 条（总数 ${r.total}）"
                                }
                            }
                            renderCart()
                        }
                    } catch (ex: Exception) {
                        runOnUiThread { status.text = "入库失败：${ex.message}" }
                    }
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    // ---------------- 样图循环（没有货也能验证实时链路） ----------------

    private fun toggleLoop() {
        loopOn = !loopOn
        btnLoop.text = if (loopOn) "停止循环" else "循环测试"
        if (!loopOn) return
        realtimeOn = true
        swRealtime.isChecked = true
        io.execute {
            val names = listOf("sample1.jpg", "sample2.jpg")
            var k = 0
            while (loopOn) {
                val bmp = try {
                    assets.open(names[k % names.size]).use { BitmapFactory.decodeStream(it) }
                } catch (e: Exception) { null }
                k++
                if (bmp != null) processRealtimeFrame(bmp)
                Thread.sleep(2500)
            }
        }
    }

    // ---------------- 原有单张模式 ----------------

    private fun takePhoto() {
        val ic = imageCapture ?: run {
            Toast.makeText(this, "相机未就绪", Toast.LENGTH_SHORT).show()
            return
        }
        if (busy) return
        busy = true
        status.text = "拍照中…"
        val file = File(cacheDir, "shot_${System.currentTimeMillis()}.jpg")
        val opts = ImageCapture.OutputFileOptions.Builder(file).build()
        ic.takePicture(opts, ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(output: ImageCapture.OutputFileResults) { decodeAndRun(file) }
                override fun onError(exc: ImageCaptureException) {
                    busy = false
                    status.text = "拍照失败：${exc.message}"
                }
            })
    }

    private fun loadFromUri(uri: Uri) {
        if (busy) return
        busy = true
        status.text = "读取图片…"
        io.execute {
            try {
                val bmp = decodeWithExif(contentResolver.openInputStream(uri), null)
                    ?: throw IllegalStateException("图片解码失败")
                run(bmp)
            } catch (e: Exception) {
                busy = false
                runOnUiThread { status.text = "读图失败：${e.message}" }
            }
        }
    }

    private fun decodeAndRun(file: File) {
        io.execute {
            val bmp = decodeWithExif(null, file.absolutePath)
            if (bmp == null) {
                busy = false
                runOnUiThread { status.text = "图片解码失败" }
                return@execute
            }
            run(bmp)
        }
    }

    private fun run(bmp: Bitmap) {
        val e = engine
        if (e == null) {
            busy = false
            runOnUiThread { status.text = "模型还没加载完，请稍等" }
            return
        }
        runOnUiThread { status.text = "识别中…（端侧推理，首次会慢一点）" }
        val (hits, ms) = e.recognize(bmp)
        runOnUiThread {
            busy = false
            lastFrame = bmp
            lastHits = hits
            showResult(bmp, hits, ms)
        }
    }

    private fun showResult(bmp: Bitmap, hits: List<Hit>, ms: Long) {
        val matched = hits.filter { it.matched }
        val unknown = hits.filter { !it.matched }
        val total = matched.sumOf { it.sku.price }

        val sb = StringBuilder()
        sb.append("识别：${hits.size} 件，命中 ${matched.size}，未识别 ${unknown.size}，耗时 ${ms}ms\n")
        for ((i, h) in matched.withIndex()) {
            sb.append(String.format("%d. %-14s ¥%.1f  (%.2f)\n", i + 1, h.sku.name, h.sku.price, h.score))
        }
        for (h in unknown) {
            sb.append(String.format("？ 未识别（最高分 %.2f，可能是新商品/遮挡）\n", h.score))
        }
        sb.append(String.format("合计：¥%.2f", total))
        resultText.text = sb.toString()
        status.text = "端侧完成：${hits.size} 件 / ${ms}ms"
        val out = bmp.copy(Bitmap.Config.ARGB_8888, true)
        val c = Canvas(out)
        val stroke = max(4f, out.width / 220f)
        val p = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = stroke }
        val tp = Paint(Paint.ANTI_ALIAS_FLAG).apply { textSize = max(24f, out.width / 26f); color = Color.WHITE }
        var n = 0
        for (h in hits) {
            p.color = if (h.matched) Color.rgb(46, 204, 113) else Color.rgb(231, 76, 60)
            c.drawRect(h.box, p)
            n++
            c.drawText(if (h.matched) "$n" else "?", h.box.left + stroke * 2, max(tp.textSize + stroke, h.box.top + tp.textSize), tp)
        }
        resultImage.setImageBitmap(out)
        resultImage.visibility = View.VISIBLE
    }

    private fun resetView() {
        resultImage.visibility = View.GONE
        resultImage.setImageDrawable(null)
        resultText.text = ""
        tracks.clear()
        cartCount.clear()
        cartSku.clear()
        pending.clear()
        renderPending()
        frameCount = 0
        status.text = "把商品放到画面里，按“拍照识别”，或打开“实时识别”"
    }

    private fun runSample() {
        if (busy) return
        busy = true
        status.text = "样图自检中…"
        io.execute {
            try {
                val name = if (System.currentTimeMillis() % 2 == 0L) "sample1.jpg" else "sample2.jpg"
                val bmp = assets.open(name).use { BitmapFactory.decodeStream(it) }!!
                run(bmp)
            } catch (e: Exception) {
                busy = false
                runOnUiThread { status.text = "自检失败：${e.message}" }
            }
        }
    }

    private fun decodeWithExif(stream: InputStream?, path: String?): Bitmap? {
        val opts = BitmapFactory.Options().apply { inSampleSize = 1 }
        var bmp = if (path != null) BitmapFactory.decodeFile(path, opts)
        else stream?.use { BitmapFactory.decodeStream(it, null, opts) }
        if (bmp == null) return null
        val exif = try {
            if (path != null) ExifInterface(path) else null
        } catch (e: Exception) { null }
        val deg = when (exif?.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90
            ExifInterface.ORIENTATION_ROTATE_180 -> 180
            ExifInterface.ORIENTATION_ROTATE_270 -> 270
            else -> 0
        }
        if (deg != 0) {
            val m = android.graphics.Matrix().apply { postRotate(deg.toFloat()) }
            val r = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
            if (r !== bmp) bmp.recycle()
            bmp = r
        }
        return bmp
    }

    override fun onDestroy() {
        super.onDestroy()
        loopOn = false
        io.shutdown()
        // 不关 SampleStore：它是进程内单例，Activity 重建后还要继续用；连接池随进程一起回收
    }
}

