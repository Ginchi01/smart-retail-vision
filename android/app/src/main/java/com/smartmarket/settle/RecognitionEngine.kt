package com.smartmarket.settle

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONArray
import java.io.ByteArrayOutputStream
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** 单个 SKU 商品信息 */
data class Sku(val id: String, val name: String, val price: Double, val pack: String)

/** 一条识别结果 */
data class Hit(
    val sku: Sku,
    val score: Float,
    val votes: Int,
    val matched: Boolean,
    val box: RectF,
    val margin: Float = 0f
)

/**
 * 端侧识别引擎：YOLOv8 检测（ONNX，含 NMS） + DenseNet121 特征图（ONNX） + 颜色直方图 + 余弦检索。
 *
 * 与电脑端 app/core 完全同源：
 *  - 检测：letterbox 640、conf 0.30
 *  - 裁切：bbox 外扩 4%，letterbox 到 384（白边 4%），不拉伸
 *  - 特征 7552 维 = 1024 全局 + 6×1024（2×3 网格局部，权重 0.5）+ 384 HSV 直方图（权重 0.45）
 *    先分块归一化再拼，TTA（原图 + 水平翻转）取平均
 *  - 检索：top-5 投票，阈值 0.62；top1 必须领先 top2 ≥ 0.03（第二名按全库 SKU 最高分算，不是 top-5 窗口内）（低于 0.03 的一律判未识别：目录外商品 margin 实测 < 0.03），否则判未识别
 *  - 后处理：同一件商品的重叠框去重（IoU≥0.25 或包含度≥0.8 只留已识别/高分那框）
 */
class RecognitionEngine(context: Context, private val store: SampleStore) {

    companion object {
        private const val TAG = "Engine"
        const val THRESHOLD = 0.62f
        const val MARGIN_MIN = 0.03f
        const val YOLO_CONF = 0.30f
        const val TOPK = 5
        const val MIN_VOTES = 2
        // 同分决胜头（2026-12-01 强化，与电脑端 app/core/db.py 同一套参数）
        const val HEAD_MAX_ROWS = 400            // 行数太多手机上解方程太慢，超过就只走 kNN
        const val HEAD_LAMBDA = 1.0
        const val HEAD_MIN_CONF = 0.20f
        const val HEAD_MIN_MARGIN = 0.08f
        const val HEAD_MIN_SAMPLES = 3
        const val HEAD_MIN_KNN = 0.45f
        // 近邻并列仲裁：kNN 前两名几乎并列时，允许非常确定的头改判
        const val HEAD_ARBITER_NEAR = 0.02f
        const val HEAD_ARBITER_CONF = 0.22f
        const val HEAD_ARBITER_MARGIN = 0.10f
        const val COLOR_WEIGHT = 0.45f
        const val PATCH_WEIGHT = 0.5f
        const val INPUT_SIZE = 384
        const val CROP_MARGIN = 0.04f
        const val DIM_BASE = 1024            // 主干通道
        const val GRID_H = 12                // 384 输入下特征图 12×12
        const val GRID_W = 12
        const val GRID_ROWS = 2              // 2×3 网格
        const val GRID_COLS = 3
        const val DIM_GLOBAL = DIM_BASE
        const val DIM_PATCH = DIM_BASE * GRID_ROWS * GRID_COLS
        const val DIM_SEM = DIM_GLOBAL + DIM_PATCH
        const val DIM_TOTAL = DIM_SEM + 384
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val yolo: OrtSession
    private val dense: OrtSession
    val skus: List<Sku>
    val rows: Int get() = store.rowCount

    init {
        val opts = OrtSession.SessionOptions()
        opts.setIntraOpNumThreads(max(2, Runtime.getRuntime().availableProcessors() / 2))
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        yolo = env.createSession(readAsset(context, "yolo_product_nms.onnx"), opts)
        dense = env.createSession(readAsset(context, "densenet121_grid.onnx"), opts)
        skus = store.skus
        Log.i(TAG, "加载完成：SKU=${skus.size} 特征行=$rows 维度=$DIM_TOTAL")
    }

    /** 识别一张图，返回命中列表（含未识别）与耗时；tta=false 时跳过水平翻转，实时模式用 */
    fun recognize(src: Bitmap, tta: Boolean = true): Pair<List<Hit>, Long> {
        val t0 = System.currentTimeMillis()
        val img = limitLongSide(src, 1600)
        val boxes = detect(img)
        if (boxes.isEmpty()) return Pair(emptyList(), System.currentTimeMillis() - t0)

        val hits = ArrayList<Hit>(boxes.size)
        for (b in boxes) {
            val crop = cropAndLetterbox(img, b, CROP_MARGIN, INPUT_SIZE, 0.04f)
            val emb = embed(crop, tta)
            crop.recycle()
            val m = match(emb)
            val sku = skus.firstOrNull { it.id == m.skuId } ?: skus.first()
            hits.add(Hit(sku, m.score, m.votes, m.passed, b, m.margin))
        }
        return Pair(dedupe(hits), System.currentTimeMillis() - t0)
    }

    /** 实时帧：一张图一次，跳过 TTA，约省一半时间 */
    fun recognizeRealtime(src: Bitmap): Pair<List<Hit>, Long> = recognize(src, tta = false)

    /** 给「采集样本」用：按框裁出 384 图，并算它自己的特征 */
    fun cropOf(src: Bitmap, box: RectF): Bitmap = cropAndLetterbox(limitLongSide(src, 1600), box, CROP_MARGIN, INPUT_SIZE, 0.04f)
    fun embedOf(crop: Bitmap): FloatArray = embed(crop, false)

    /** 同一件商品的重叠框只留一个：已识别优先，其次分数高 */
    private fun dedupe(items: List<Hit>): List<Hit> {
        val sorted = items.sortedWith(compareByDescending<Hit> { it.matched }.thenByDescending { it.score })
        val keep = ArrayList<Hit>()
        for (h in sorted) {
            var dup = false
            for (k in keep) {
                val ia = inter(h.box, k.box)
                if (ia <= 0f) continue
                val aH = h.box.width() * h.box.height()
                val aK = k.box.width() * k.box.height()
                val iou = ia / max(1e-6f, aH + aK - ia)
                if (iou >= 0.25f || ia / max(1e-6f, min(aH, aK)) >= 0.80f) {
                    dup = true
                    break
                }
            }
            if (!dup) keep.add(h)
        }
        return keep
    }

    private fun inter(a: RectF, b: RectF): Float {
        val x1 = max(a.left, b.left)
        val y1 = max(a.top, b.top)
        val x2 = min(a.right, b.right)
        val y2 = min(a.bottom, b.bottom)
        return max(0f, x2 - x1) * max(0f, y2 - y1)
    }

    // ---------------- 检测 ----------------

    private fun detect(img: Bitmap): List<RectF> {
        val size = 640
        val w = img.width
        val h = img.height
        val s = min(size.toFloat() / w, size.toFloat() / h)
        val nw = Math.round(w * s)
        val nh = Math.round(h * s)
        val ox = (size - nw) / 2
        val oy = (size - nh) / 2

        val lb = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val c = Canvas(lb)
        c.drawColor(Color.rgb(114, 114, 114))
        val p = Paint(Paint.FILTER_BITMAP_FLAG)
        c.drawBitmap(img, null, RectF(ox.toFloat(), oy.toFloat(), (ox + nw).toFloat(), (oy + nh).toFloat()), p)

        val px = IntArray(size * size)
        lb.getPixels(px, 0, size, 0, 0, size, size)
        lb.recycle()
        val buf = FloatBuffer.allocate(3 * size * size)
        for (ch in 0..2) {
            for (i in px.indices) {
                val v = px[i]
                val c0 = when (ch) {
                    0 -> (v shr 16) and 0xFF
                    1 -> (v shr 8) and 0xFF
                    else -> v and 0xFF
                }
                buf.put(ch * size * size + i, c0 / 255f)
            }
        }
        buf.rewind()
        val tensor = OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, size.toLong(), size.toLong()))
        val res = yolo.run(mapOf("images" to tensor))
        @Suppress("UNCHECKED_CAST")
        val out = res[0].value as Array<Array<FloatArray>>   // [1][300][6]
        tensor.close()
        res.close()

        val boxes = ArrayList<RectF>()
        for (row in out[0]) {
            val score = row[4]
            if (score < YOLO_CONF) continue
            var x1 = (row[0] - ox) / s
            var y1 = (row[1] - oy) / s
            var x2 = (row[2] - ox) / s
            var y2 = (row[3] - oy) / s
            x1 = x1.coerceIn(0f, w.toFloat()); x2 = x2.coerceIn(0f, w.toFloat())
            y1 = y1.coerceIn(0f, h.toFloat()); y2 = y2.coerceIn(0f, h.toFloat())
            if (x2 - x1 < 4 || y2 - y1 < 4) continue
            boxes.add(RectF(x1, y1, x2, y2))
        }
        return boxes
    }

    // ---------------- 裁切 ----------------

    private fun cropAndLetterbox(img: Bitmap, box: RectF, margin: Float, out: Int, padRatio: Float): Bitmap {
        val px = (box.width() * margin)
        val py = (box.height() * margin)
        val x0 = (box.left - px).coerceAtLeast(0f)
        val y0 = (box.top - py).coerceAtLeast(0f)
        val x1 = (box.right + px).coerceAtMost(img.width.toFloat())
        val y1 = (box.bottom + py).coerceAtMost(img.height.toFloat())
        val cw = max(2, (x1 - x0).toInt())
        val chh = max(2, (y1 - y0).toInt())
        val crop = Bitmap.createBitmap(img, x0.toInt(), y0.toInt(), min(cw, img.width - x0.toInt()), min(chh, img.height - y0.toInt()))

        val target = (out * (1 - 2 * padRatio)).toInt()
        val sc = min(target.toFloat() / crop.width, target.toFloat() / crop.height)
        val nw = max(1, Math.round(crop.width * sc))
        val nh = max(1, Math.round(crop.height * sc))
        val canvas = Bitmap.createBitmap(out, out, Bitmap.Config.ARGB_8888)
        val c = Canvas(canvas)
        c.drawColor(Color.WHITE)
        val ox = (out - nw) / 2
        val oy = (out - nh) / 2
        c.drawBitmap(crop, null, RectF(ox.toFloat(), oy.toFloat(), (ox + nw).toFloat(), (oy + nh).toFloat()),
            Paint(Paint.FILTER_BITMAP_FLAG))
        if (crop !== img) crop.recycle()
        return canvas
    }

    // ---------------- 特征 ----------------

    private fun flipH(src: Bitmap): Bitmap {
        val m = Matrix()
        m.preScale(-1f, 1f)
        return Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
    }

    private fun embed(crop: Bitmap, tta: Boolean): FloatArray {
        val semA = semFeat(crop)
        if (tta) {
            val flip = flipH(crop)
            val semB = semFeat(flip)
            flip.recycle()
            // TTA：两路语义特征取平均再归一化
            for (i in 0 until DIM_SEM) semA[i] = (semA[i] + semB[i]) * 0.5f
        }
        var s = 0.0
        for (i in 0 until DIM_SEM) s += semA[i].toDouble() * semA[i]
        val sn = sqrt(s) + 1e-8
        for (i in 0 until DIM_SEM) semA[i] = (semA[i] / sn.toFloat())

        // 颜色直方图（只对原图，与电脑端一致）
        val hist = colorHist(crop)

        val emb = FloatArray(DIM_TOTAL)
        for (i in 0 until DIM_SEM) emb[i] = semA[i]
        for (i in 0 until 384) emb[DIM_SEM + i] = COLOR_WEIGHT * hist[i]
        var n2 = 0.0
        for (i in emb.indices) n2 += emb[i].toDouble() * emb[i]
        n2 = sqrt(n2) + 1e-8
        for (i in emb.indices) emb[i] = (emb[i] / n2.toFloat())
        return emb
    }

    /** 主干特征图 → 全局池化 + 2×3 网格局部特征（分块归一化后按权重拼接） */
    private fun semFeat(bmp: Bitmap): FloatArray {
        val n = INPUT_SIZE
        val px = IntArray(n * n)
        bmp.getPixels(px, 0, n, 0, 0, n, n)

        val buf = FloatBuffer.allocate(3 * n * n)
        for (ch in 0..2) {
            for (i in px.indices) {
                val v = px[i]
                val c0 = when (ch) {
                    0 -> (v shr 16) and 0xFF
                    1 -> (v shr 8) and 0xFF
                    else -> v and 0xFF
                }
                buf.put(ch * n * n + i, (c0 / 255f - MEAN[ch]) / STD[ch])
            }
        }
        buf.rewind()
        val tensor = OnnxTensor.createTensor(env, buf, longArrayOf(1, 3, n.toLong(), n.toLong()))
        val res = dense.run(mapOf("input" to tensor))
        @Suppress("UNCHECKED_CAST")
        val fmap = res[0].value as Array<Array<Array<FloatArray>>>   // [1][1024][12][12]
        tensor.close()
        res.close()

        val ch0 = fmap[0]
        val sem = FloatArray(DIM_SEM)

        // 1) 全局平均池化
        for (c in 0 until DIM_BASE) {
            var sum = 0f
            val plane = ch0[c]
            for (y in 0 until GRID_H) {
                val row = plane[y]
                for (x in 0 until GRID_W) sum += row[x]
            }
            sem[c] = sum / (GRID_H * GRID_W).toFloat()
        }
        l2norm(sem, 0, DIM_BASE)

        // 2) 2×3 网格：每块先归一化，再乘权重
        val bh = GRID_H / GRID_ROWS      // 6
        val bw = GRID_W / GRID_COLS      // 4
        for (p in 0 until GRID_ROWS * GRID_COLS) {
            val off = DIM_GLOBAL + p * DIM_BASE
            val by = (p / GRID_COLS) * bh
            val bx = (p % GRID_COLS) * bw
            for (c in 0 until DIM_BASE) {
                var sum = 0f
                val plane = ch0[c]
                for (y in by until by + bh) {
                    val row = plane[y]
                    for (x in bx until bx + bw) sum += row[x]
                }
                sem[off + c] = sum / (bh * bw).toFloat()
            }
            l2norm(sem, off, DIM_BASE)
            for (c in 0 until DIM_BASE) sem[off + c] *= PATCH_WEIGHT
        }

        l2norm(sem, 0, DIM_SEM)
        return sem
    }

    private fun l2norm(a: FloatArray, off: Int, len: Int) {
        var s = 0.0
        for (i in off until off + len) s += a[i].toDouble() * a[i]
        val n = sqrt(s) + 1e-8
        for (i in off until off + len) a[i] = (a[i] / n.toFloat())
    }

    /** 中部 70% 区域的 HSV 6×8×8 直方图，L2 归一化（与 cv2.normalize 默认一致） */
    private fun colorHist(bmp: Bitmap): FloatArray {
        val n = INPUT_SIZE
        val px = IntArray(n * n)
        bmp.getPixels(px, 0, n, 0, 0, n, n)
        val y0 = (n * 0.15).toInt()
        val y1 = (n * 0.85).toInt()
        val x0 = (n * 0.15).toInt()
        val x1 = (n * 0.85).toInt()
        val hist = FloatArray(384)
        for (y in y0 until y1) {
            for (x in x0 until x1) {
                val v = px[y * n + x]
                val r = (v shr 16) and 0xFF
                val g = (v shr 8) and 0xFF
                val b = v and 0xFF
                val mx = max(r, max(g, b))
                val mn = min(r, min(g, b))
                val d = mx - mn
                val s = if (mx == 0) 0f else 255f * d / mx
                val vv = mx
                var hh = 0f
                if (d != 0) {
                    hh = when (mx) {
                        r -> 60f * ((g - b).toFloat() / d)
                        g -> 60f * (2f + (b - r).toFloat() / d)
                        else -> 60f * (4f + (r - g).toFloat() / d)
                    }
                    if (hh < 0f) hh += 360f
                }
                val oh = hh / 2f   // OpenCV H 范围 0~180
                val hb = min(5, (oh / 30f).toInt())
                val sb = min(7, (s / 32f).toInt())
                val vb = min(7, (vv / 32f).toInt())
                hist[(hb * 8 + sb) * 8 + vb] += 1f
            }
        }
        var norm = 0.0
        for (i in hist.indices) norm += hist[i].toDouble() * hist[i]
        norm = sqrt(norm)
        if (norm > 1e-8) for (i in hist.indices) hist[i] = (hist[i] / norm.toFloat())
        return hist
    }

    // ---------------- 检索 ----------------

    private data class Cand(val id: String, val votes: Int, val score: Float)
    private data class Match(val skuId: String, val score: Float, val votes: Int,
                             val margin: Float, val passed: Boolean, val via: String,
                             val headConf: Float, val headMargin: Float)

    // 决胜头：A = (K+λI)^-1 Y，K 是库内样本余弦 Gram；预测 scores = sims @ A
    @Volatile private var headA: FloatArray? = null
    @Volatile private var headClasses: List<String> = emptyList()
    @Volatile private var headRows: Int = -1

    /** 训练/刷新决胜头；样本增减后调用（在后台线程跑，1~2 秒） */
    fun rebuildHead() {
        val n = store.rowCount
        if (n < 2 || n > HEAD_MAX_ROWS) {
            headA = null; headRows = -1
            return
        }
        val mat = store.matrix.copyOf()
        val ids = ArrayList(store.rowId)
        val classes = ids.distinct().sorted()
        val K = DoubleArray(n * n)
        for (i in 0 until n) {
            val oi = i * DIM_TOTAL
            for (j in 0..i) {
                var dot = 0f
                val oj = j * DIM_TOTAL
                for (d in 0 until DIM_TOTAL) dot += mat[oi + d] * mat[oj + d]
                K[i * n + j] = dot.toDouble()
                K[j * n + i] = dot.toDouble()
            }
        }
        val c = classes.size
        val B = DoubleArray(n * c)
        for (i in 0 until n) {
            val k = classes.indexOf(ids[i])
            if (k >= 0) B[i * c + k] = 1.0
        }
        for (i in 0 until n) K[i * n + i] += HEAD_LAMBDA
        if (!cholSolve(K, n, B, c)) {
            headA = null; headRows = -1
            return
        }
        val A = FloatArray(n * c)
        for (i in A.indices) A[i] = B[i].toFloat()
        headA = A
        headClasses = classes
        headRows = n
    }

    /** Cholesky 解 (K+λI)X = B；B 按行存 n×cols，解回写 B。失败返回 false */
    private fun cholSolve(K: DoubleArray, n: Int, B: DoubleArray, cols: Int): Boolean {
        val L = DoubleArray(n * n)
        for (i in 0 until n) {
            for (j in 0..i) {
                var s = K[i * n + j]
                for (k in 0 until j) s -= L[i * n + k] * L[j * n + k]
                if (i == j) {
                    if (s <= 0.0) return false
                    L[i * n + i] = Math.sqrt(s)
                } else {
                    L[i * n + j] = s / L[j * n + j]
                }
            }
        }
        for (col in 0 until cols) {
            val y = DoubleArray(n)
            for (i in 0 until n) {
                var s = B[i * cols + col]
                for (k in 0 until i) s -= L[i * n + k] * y[k]
                y[i] = s / L[i * n + i]
            }
            val x = DoubleArray(n)
            for (i in n - 1 downTo 0) {
                var s = y[i]
                for (k in i + 1 until n) s -= L[k * n + i] * x[k]
                x[i] = s / L[i * n + i]
            }
            for (i in 0 until n) B[i * cols + col] = x[i]
        }
        return true
    }

    private fun match(q: FloatArray): Match {
        val n = store.rowCount
        val mat = store.matrix
        val ids = store.rowId
        val sims = FloatArray(n)
        for (r in 0 until n) {
            var dot = 0f
            val off = r * DIM_TOTAL
            for (i in 0 until DIM_TOTAL) dot += q[i] * mat[off + i]
            sims[r] = dot
        }
        // 每个 SKU 取「全库」最高分：top-k 窗口被同一 SKU 占满时，窗口内算第二名会得到 0，
        // margin 虚高，目录外商品会被直接放行（实测元气森林 0.787 被当脉动）。
        val skuBest = LinkedHashMap<String, Float>()
        for (r in 0 until n) {
            val id = ids[r]
            skuBest[id] = max(skuBest[id] ?: 0f, sims[r])
        }
        val order = (0 until n).sortedByDescending { sims[it] }.take(TOPK)
        val votes = LinkedHashMap<String, Int>()
        for (r in order) {
            val id = ids[r]
            votes[id] = (votes[id] ?: 0) + 1
        }
        val cands = skuBest.keys.map { Cand(it, votes[it] ?: 0, skuBest[it] ?: 0f) }
            .sortedWith(compareByDescending<Cand> { it.score }.thenByDescending { it.votes })
        val top = cands.first()
        val second = if (cands.size > 1) cands[1].score else 0f
        val margin = max(0f, top.score - second)
        val passed = if (top.votes >= MIN_VOTES) {
            top.score >= THRESHOLD && margin >= MARGIN_MIN
        } else {
            top.score >= max(THRESHOLD, 0.80f) && margin >= MARGIN_MIN
        }

        // 同分决胜：kNN 判不出，但线性头非常肯定 → 放行
        //  (a) 头与 kNN 第一名一致 → via=head
        //  (b) kNN 前两名几乎并列（同一件被两个近重复 SKU 拉扯）→ 采用头的改判，via=arbiter
        var ok = passed
        var via = "knn"
        var hConf = 0f
        var hMargin = 0f
        var chosen = top
        var chosenMargin = margin
        val A = headA
        if (!ok && A != null && headRows == n && top.score >= HEAD_MIN_KNN) {
            val classesList = headClasses
            val c = classesList.size
            val hs = FloatArray(c)
            for (r in 0 until n) {
                val s = sims[r]
                val off = r * c
                for (k in 0 until c) hs[k] += s * A[off + k]
            }
            var bi = 0
            var bv = hs[0]
            var si = -1
            var sv = -2f
            for (k in 1 until c) {
                val v = hs[k]
                if (v > bv) { si = bi; sv = bv; bi = k; bv = v } else if (v > sv) { sv = v; si = k }
            }
            hConf = bv
            hMargin = if (si >= 0) bv - sv else 0f
            val hSku = classesList[bi]
            val count = ids.count { it == hSku }
            if (hSku == top.id && count >= HEAD_MIN_SAMPLES &&
                hConf >= HEAD_MIN_CONF && hMargin >= HEAD_MIN_MARGIN) {
                ok = true
                via = "head"
            } else {
                // 近邻并列仲裁：头选的是 kNN 前两名之一，且两者分数几乎并列
                val inTop2 = cands.size > 1 && (hSku == cands[0].id || hSku == cands[1].id)
                val nearTie = top.score - (skuBest[hSku] ?: 0f) <= HEAD_ARBITER_NEAR
                if (inTop2 && nearTie && count >= HEAD_MIN_SAMPLES &&
                    hConf >= HEAD_ARBITER_CONF && hMargin >= HEAD_ARBITER_MARGIN) {
                    val hScore = skuBest[hSku] ?: top.score
                    val other = skuBest.filterKeys { it != hSku }.values.maxOrNull() ?: 0f
                    chosen = Cand(hSku, votes[hSku] ?: 0, hScore)
                    chosenMargin = max(0f, hScore - other)
                    ok = true
                    via = "arbiter"
                }
            }
        }
        return Match(chosen.id, chosen.score, chosen.votes, chosenMargin, ok, via, hConf, hMargin)
    }

    // ---------------- 工具 ----------------

    private fun limitLongSide(src: Bitmap, maxSide: Int): Bitmap {
        val w = src.width
        val h = src.height
        val longSide = max(w, h)
        if (longSide <= maxSide) return src
        val sc = maxSide.toFloat() / longSide
        return Bitmap.createScaledBitmap(src, (w * sc).toInt(), (h * sc).toInt(), true)
    }

    private fun readAsset(context: Context, name: String): ByteArray {
        context.assets.open(name).use { input ->
            val out = ByteArrayOutputStream()
            val buf = ByteArray(8192)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                out.write(buf, 0, n)
            }
            return out.toByteArray()
        }
    }

    private fun readAssetText(context: Context, name: String): String =
        String(readAsset(context, name), Charsets.UTF_8)

    private fun ByteArray2Float(bytes: ByteArray): FloatBuffer =
        java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
}



