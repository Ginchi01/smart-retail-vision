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
    }

    var matrix: FloatArray = FloatArray(0)
        private set
    var rowId: MutableList<String> = ArrayList()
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
        val chunks = ArrayList<ByteArray>()
        db.rawQuery("SELECT sku_id,vec FROM features ORDER BY id", null).use { c ->
            while (c.moveToNext()) {
                ids.add(c.getString(0))
                chunks.add(c.getBlob(1))
            }
        }
        rowId = ids
        rowCount = ids.size
        matrix = FloatArray(rowCount * DIM)
        for (r in 0 until rowCount) {
            val fb = ByteBuffer.wrap(chunks[r]).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            fb.get(matrix, r * DIM, DIM)
        }
    }

    /** 追加一条样本，返回加完后的总条数 */
    fun addSample(skuId: String, vec: FloatArray, src: String): Int {
        require(vec.size == DIM) { "特征维度应为 $DIM，实际 ${vec.size}" }
        if (rowCount >= MAX_ROWS) throw IllegalStateException("样本库已达 $MAX_ROWS 条上限，请先清理")
        val buf = ByteBuffer.allocate(DIM * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in vec) buf.putFloat(v)
        writableDatabase.execSQL(
            "INSERT INTO features(sku_id,vec,src,ts) VALUES(?,?,?,?)",
            arrayOf(skuId, buf.array(), src, System.currentTimeMillis())
        )
        val bigger = FloatArray((rowCount + 1) * DIM)
        System.arraycopy(matrix, 0, bigger, 0, rowCount * DIM)
        System.arraycopy(vec, 0, bigger, rowCount * DIM, DIM)
        matrix = bigger
        rowId.add(skuId)
        rowCount += 1
        return rowCount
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
