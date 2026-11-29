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
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import java.io.File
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

    private var imageCapture: ImageCapture? = null
    private val io = Executors.newSingleThreadExecutor()
    private var engine: RecognitionEngine? = null
    private var busy = false

    private val galleryLauncher = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) loadFromUri(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        preview = findViewById(R.id.preview)
        resultImage = findViewById(R.id.resultImage)
        status = findViewById(R.id.status)
        resultText = findViewById(R.id.resultText)
        btnShoot = findViewById(R.id.btnShoot)
        btnGallery = findViewById(R.id.btnGallery)
        btnRescan = findViewById(R.id.btnRescan)
        btnSample = findViewById(R.id.btnSample)

        btnShoot.setOnClickListener { takePhoto() }
        btnGallery.setOnClickListener { galleryLauncher.launch("image/*") }
        btnRescan.setOnClickListener { resetView() }
        btnSample.setOnClickListener { runSample() }

        status.text = "正在加载模型（约 40MB）…"
        io.execute {
            val t0 = System.currentTimeMillis()
            val e = RecognitionEngine(applicationContext)
            val ms = System.currentTimeMillis() - t0
            runOnUiThread {
                engine = e
                status.text = "就绪：${e.skus.size} 个商品 / ${e.rows} 条特征，模型加载 ${ms}ms"
                btnShoot.isEnabled = true
            }
        }
        btnShoot.isEnabled = false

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
            status.text = "没有相机权限，可以用“相册选图”测试"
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
            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, previewUseCase, imageCapture)
            } catch (e: Exception) {
                status.text = "相机启动失败：${e.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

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
                override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                    decodeAndRun(file)
                }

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

    /** 在后台线程里跑识别并回到 UI */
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
        drawBoxes(bmp, hits)
    }

    private fun drawBoxes(bmp: Bitmap, hits: List<Hit>) {
        val out = bmp.copy(Bitmap.Config.ARGB_8888, true)
        val c = Canvas(out)
        val stroke = max(4f, out.width / 220f)
        val p = Paint(Paint.ANTI_ALIAS_FLAG)
        p.style = Paint.Style.STROKE
        p.strokeWidth = stroke
        val tp = Paint(Paint.ANTI_ALIAS_FLAG)
        tp.textSize = max(24f, out.width / 26f)
        var n = 0
        for (h in hits) {
            val ok = h.matched
            p.color = if (ok) Color.rgb(46, 204, 113) else Color.rgb(231, 76, 60)
            c.drawRect(h.box, p)
            n++
            val label = if (ok) "$n" else "?"
            tp.color = Color.WHITE
            c.drawText(label, h.box.left + stroke * 2, max(tp.textSize + stroke, h.box.top + tp.textSize), tp)
        }
        resultImage.setImageBitmap(out)
        resultImage.visibility = android.view.View.VISIBLE
    }

    private fun resetView() {
        resultImage.visibility = android.view.View.GONE
        resultImage.setImageDrawable(null)
        resultText.text = ""
        status.text = "把商品放到画面里，按“拍照识别”"
    }

    /** 用内置样图自检（不需要相机和商品，用于验证端侧模型是否正常） */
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

    /** 按 EXIF 方向把照片摆正 */
    private fun decodeWithExif(stream: InputStream?, path: String?): Bitmap? {
        val opts = BitmapFactory.Options().apply { inSampleSize = 1 }
        var bmp = if (path != null) BitmapFactory.decodeFile(path, opts)
        else stream?.use { BitmapFactory.decodeStream(it, null, opts) }
        if (bmp == null) return null
        val exif = try {
            if (path != null) ExifInterface(path) else null
        } catch (e: Exception) {
            null
        }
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
        io.shutdown()
    }
}
