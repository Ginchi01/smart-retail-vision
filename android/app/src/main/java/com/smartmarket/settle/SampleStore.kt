package com.smartmarket.settle

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.json.JSONArray
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * 端侧样本库：把 7552 维特征从 assets 一次性导入 SQLite，之后可以一直往里加样本。
 *
 * - features 表：每行一条特征（sku_id + 7552 float32）
 * - records 表：每识别确认一件记一条（时间、SKU、单价、分数）
 * - 首次启动导入 224 条；家里加样本时直接 append，识别时用「资产 224 + 新增」全量检索
 */
class SampleStore(private val context: Context) : SQLiteOpenHelper(context, "smartmarket.db", null, 1) {

    companion object {
        const val DIM = 7552
        const val MAX_ROWS = 4000          // 内存里 4000×7552 float ≈ 120 MB，超过就提示清理
        const val CAP_PER_SKU = 12         // 每个 SKU 最多留 12 条：离线实测比堆到 40 条更稳，未知商品不会误放行
        const val DUP_COS = 0.96f          // 和已有样本像到 0.96 = 同一角度，不再收
        const val CONFLICT_COS = 0.96f     // 别的 SKU 像到 0.96 = 疑似标错，拒绝入库

        /** 进程内单例：Activity 重建（旋转、从后台回来）时不能换一个新的 helper 把连接池关掉 */
        @Volatile private var inst: SampleStore? = null

        @Synchronized
        fun get(context: Context): SampleStore {
            return inst ?: SampleStore(context.applicationContext).also { inst = it }
        }
    }

    /** 入库结果：status = added / duplicate / replaced / conflict */
    data class AddResult(
        val status: String,
        val total: Int,
        val skuCount: Int,
        val sim: Float = 0f,
        val conflictSku: String = ""
    )

    var matrix: FloatArray = FloatArray(0)
        private set
    var rowId: MutableList<String> = ArrayList()
        private set
    var rowDbId: MutableList<Long> = ArrayList()
        private set
    var rowCount: Int = 0
        private set
    var skus: List<Sku> = emptyList()
        private set
    var importedFromAssets = false
        private set

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE skus(id TEXT PRIMARY KEY,name TEXT,price REAL,pack TEXT)")
        db.execSQL("CREATE TABLE features(id INTEGER PRIMARY KEY AUTOINCREMENT,sku_id TEXT,vec BLOB,src TEXT,ts INTEGER)")
        db.execSQL("CREATE INDEX idx_feat_sku ON features(sku_id)")
        db.execSQL("CREATE TABLE records(id INTEGER PRIMARY KEY AUTOINCREMENT,ts INTEGER,sku_id TEXT,name TEXT,price REAL,score REAL,mode TEXT)")
        db.execSQL("CREATE INDEX idx_rec_ts ON records(ts)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {}

    /** 首次启动：assets 的 224 条特征 + 28 个 SKU 入库；之后只从库里读 */
    fun ensureLoaded() {
        val db = writableDatabase
        val existing = db.rawQuery("SELECT COUNT(*) FROM features", null).use { if (it.moveToFirst()) it.getInt(0) else 0 }
        if (existing == 0) importAssets(db)
        loadSkus(db)
        loadMatrix(db)
    }

    private fun importAssets(db: SQLiteDatabase) {
        val raw = readAsset("features.f32")
        val fb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val rows = fb.capacity() / DIM
        val ids = JSONArray(readAssetText("rows.json"))
        val skuArr = JSONArray(readAssetText("skus.json"))

        db.beginTransaction()
        try {
            db.delete("features", null, null)
            db.delete("skus", null, null)
            for (i in 0 until skuArr.length()) {
                val o = skuArr.getJSONObject(i)
                db.execSQL(
                    "INSERT OR REPLACE INTO skus(id,name,price,pack) VALUES(?,?,?,?)",
                    arrayOf(o.optString("id"), o.optString("name"), o.optDouble("price", 0.0), o.optString("pack"))
                )
            }
            val buf = ByteBuffer.allocate(DIM * 4).order(ByteOrder.LITTLE_ENDIAN)
            for (r in 0 until rows) {
                val vec = FloatArray(DIM)
                fb.position(r * DIM)
                fb.get(vec)
                buf.clear()
                for (v in vec) buf.putFloat(v)
                db.execSQL(
                    "INSERT INTO features(sku_id,vec,src,ts) VALUES(?,?,?,?)",
                    arrayOf(ids.getString(r), buf.array(), "assets", System.currentTimeMillis())
                )
            }
            db.setTransactionSuccessful()
            importedFromAssets = true
        } finally {
            db.endTransaction()
        }
    }

    private fun loadSkus(db: SQLiteDatabase) {
        val list = ArrayList<Sku>()
        db.rawQuery("SELECT id,name,price,pack FROM skus ORDER BY id", null).use { c ->
            while (c.moveToNext()) list.add(Sku(c.getString(0), c.getString(1), c.getDouble(2), c.getString(3)))
        }
        skus = list
    }

    private fun loadMatrix(db: SQLiteDatabase) {
        val ids = ArrayList<String>()
        val dbIds = ArrayList<Long>()
        val chunks = ArrayList<ByteArray>()
        db.rawQuery("SELECT id,sku_id,vec FROM features ORDER BY id", null).use { c ->
            while (c.moveToNext()) {
                dbIds.add(c.getLong(0))
                ids.add(c.getString(1))
                chunks.add(c.getBlob(2))
            }
        }
        rowId = ids
        rowDbId = dbIds
        rowCount = ids.size
        matrix = FloatArray(rowCount * DIM)
        for (r in 0 until rowCount) {
            val fb = ByteBuffer.wrap(chunks[r]).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            fb.get(matrix, r * DIM, DIM)
        }
    }

    private fun cos(a: FloatArray, aOff: Int, b: FloatArray): Float {
        var s = 0.0
        for (i in 0 until DIM) s += a[aOff + i].toDouble() * b[i]
        return s.toFloat()
    }

    /**
     * 入库前做质量控制（与电脑端 app/core/db.py 的 add_feature 同一套策略）：
     * 1) 同 SKU 相似度 ≥ 0.96 → duplicate，不入库（同一角度重复拍没用）
     * 2) 别的 SKU 相似度 ≥ 0.96 → conflict，不入库（多半点错了商品）
     * 3) 该 SKU 已有 12 条 → replaced，替换掉“最冗余”的那条，保持样本多样性
     * 4) 否则 added
     */
    fun addSample(skuId: String, vecIn: FloatArray, src: String): AddResult {
        require(vecIn.size == DIM) { "特征维度应为 $DIM，实际 ${vecIn.size}" }
        val vec = FloatArray(DIM)
        System.arraycopy(vecIn, 0, vec, 0, DIM)
        var norm = 0.0
        for (v in vec) norm += v.toDouble() * v
        norm = Math.sqrt(norm) + 1e-8
        for (i in 0 until DIM) vec[i] = (vec[i] / norm).toFloat()

        if (rowCount >= MAX_ROWS) throw IllegalStateException("样本库已达 $MAX_ROWS 条上限，请先清理")

        val same = (0 until rowCount).filter { rowId[it] == skuId }
        val other = (0 until rowCount).filter { rowId[it] != skuId }

        var bestSame = -1f
        for (i in same) bestSame = maxOf(bestSame, cos(matrix, i * DIM, vec))
        if (bestSame >= DUP_COS) {
            return AddResult("duplicate", rowCount, same.size, bestSame)
        }
        var bestOther = -1f
        var bestOtherSku = ""
        for (i in other) {
            val c = cos(matrix, i * DIM, vec)
            if (c > bestOther) { bestOther = c; bestOtherSku = rowId[i] }
        }
        if (bestOther >= CONFLICT_COS) {
            return AddResult("conflict", rowCount, same.size, bestOther, bestOtherSku)
        }

        val buf = ByteBuffer.allocate(DIM * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in vec) buf.putFloat(v)

        if (same.size >= CAP_PER_SKU) {
            // 同一 SKU 里最“多余”的一条：它跟同 SKU 其它样本的最高相似度最大
            var drop = same[0]
            var dropScore = -2f
            for (i in same) {
                var m = -1f
                for (j in same) if (i != j) m = maxOf(m, cos(matrix, i * DIM, vecOfRow(j)))
                if (m > dropScore) { dropScore = m; drop = i }
            }
            writableDatabase.execSQL(
                "UPDATE features SET vec=?,src=?,ts=? WHERE id=?",
                arrayOf(buf.array(), src, System.currentTimeMillis(), rowDbId[drop])
            )
            System.arraycopy(vec, 0, matrix, drop * DIM, DIM)
            return AddResult("replaced", rowCount, same.size)
        }

        val newId = writableDatabase.insert(
            "features", null,
            android.content.ContentValues().apply {
                put("sku_id", skuId); put("vec", buf.array()); put("src", src)
                put("ts", System.currentTimeMillis())
            })
        val bigger = FloatArray((rowCount + 1) * DIM)
        System.arraycopy(matrix, 0, bigger, 0, rowCount * DIM)
        System.arraycopy(vec, 0, bigger, rowCount * DIM, DIM)
        matrix = bigger
        rowId.add(skuId)
        rowDbId.add(newId)
        rowCount += 1
        return AddResult("added", rowCount, same.size + 1)
    }

    private fun vecOfRow(i: Int): FloatArray {
        val v = FloatArray(DIM)
        System.arraycopy(matrix, i * DIM, v, 0, DIM)
        return v
    }

    fun samplesOf(skuId: String): Int =
        readableDatabase.rawQuery("SELECT COUNT(*) FROM features WHERE sku_id=?", arrayOf(skuId)).use {
            if (it.moveToFirst()) it.getInt(0) else 0
        }

    fun addRecord(skuId: String, name: String, price: Double, score: Float, mode: String) {
        writableDatabase.execSQL(
            "INSERT INTO records(ts,sku_id,name,price,score,mode) VALUES(?,?,?,?,?,?)",
            arrayOf(System.currentTimeMillis(), skuId, name, price, score, mode)
        )
    }

    /** 今日记录：件数 + 金额 */
    fun todaySummary(): Pair<Int, Double> {
        val start = java.util.Calendar.getInstance().apply {
            set(java.util.Calendar.HOUR_OF_DAY, 0); set(java.util.Calendar.MINUTE, 0)
            set(java.util.Calendar.SECOND, 0); set(java.util.Calendar.MILLISECOND, 0)
        }.timeInMillis
        readableDatabase.rawQuery("SELECT COUNT(*),IFNULL(SUM(price),0) FROM records WHERE ts>=?", arrayOf(start.toString())).use {
            if (it.moveToFirst()) return Pair(it.getInt(0), it.getDouble(1))
        }
        return Pair(0, 0.0)
    }

    fun clearToday() {
        val start = java.util.Calendar.getInstance().apply {
            set(java.util.Calendar.HOUR_OF_DAY, 0); set(java.util.Calendar.MINUTE, 0)
            set(java.util.Calendar.SECOND, 0); set(java.util.Calendar.MILLISECOND, 0)
        }.timeInMillis
        writableDatabase.execSQL("DELETE FROM records WHERE ts>=?", arrayOf(start.toString()))
    }

    private fun readAsset(name: String): ByteArray {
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

    private fun readAssetText(name: String): String = String(readAsset(name), Charsets.UTF_8)
}
