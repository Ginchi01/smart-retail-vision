# -*- coding: utf-8 -*-
"""
商品库 + 特征库 + 比对（PPT 第 5、6 节）

- SKU 信息（名称/价格/包装类别/封面）存 SQLite，可与业务系统对接
- 特征向量按 SKU 存多条（多角度注册），内存里维护矩阵做向量化余弦比对
- 比对策略：全库余弦相似度 -> 每个 SKU 取最高分 -> top-m 特征投票 -> 阈值判定
- 特征缓存：同一追踪目标（track_id）在时间窗内不重复查库（PPT"减小数据库查询次数"）
"""
import json
import os
import sqlite3
import threading
import time

import numpy as np


SCHEMA = """
CREATE TABLE IF NOT EXISTS sku (
  sku_id      TEXT PRIMARY KEY,
  name        TEXT NOT NULL,
  price       REAL NOT NULL DEFAULT 0,
  pack        TEXT DEFAULT '',
  barcode     TEXT DEFAULT '',
  cover       TEXT DEFAULT '',
  created_at  REAL NOT NULL,
  updated_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS feature (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  sku_id      TEXT NOT NULL,
  vec         BLOB NOT NULL,
  dim         INTEGER NOT NULL,
  source      TEXT DEFAULT '',
  created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feature_sku ON feature(sku_id);
CREATE TABLE IF NOT EXISTS orders (
  order_id    TEXT PRIMARY KEY,
  total       REAL NOT NULL,
  payload     TEXT NOT NULL,
  created_at  REAL NOT NULL
);
"""


class FeatureDB:
    def __init__(self, db_path, dim=None):
        self.path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()
        self.dim = dim
        self._mat = np.zeros((0, dim or 0), np.float32)
        self._sku_of_row = []
        self._reload()

    # ---------- 基础 ----------
    def _reload(self):
        with self._lock:
            rows = self._conn.execute("SELECT rowid AS rid, sku_id, vec, dim FROM feature").fetchall()
            if not rows:
                self._mat = np.zeros((0, self.dim or 0), np.float32)
                self._sku_of_row = []
                self._row_ids = []
                self._head_A = None
                self._head_classes = None
                return
            dims = {r["dim"] for r in rows}
            if len(dims) > 1:
                raise RuntimeError("特征维度不一致，请重建特征库: %s" % dims)
            dim = dims.pop()
            self.dim = dim
            mat = np.stack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows])
            mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
            self._mat = mat.astype(np.float32)
            self._sku_of_row = [r["sku_id"] for r in rows]
            self._row_ids = [int(r["rid"]) for r in rows]
            self._head_A = None
            self._head_classes = None

    # ---------- SKU ----------
    def upsert_sku(self, sku_id, name, price, pack="", barcode="", cover=""):
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO sku(sku_id,name,price,pack,barcode,cover,created_at,updated_at)"
                " VALUES(?,?,?,?,?,?,?,?)"
                " ON CONFLICT(sku_id) DO UPDATE SET name=excluded.name, price=excluded.price,"
                " pack=excluded.pack, barcode=excluded.barcode,"
                " cover=CASE WHEN excluded.cover='' THEN sku.cover ELSE excluded.cover END,"
                " updated_at=excluded.updated_at",
                (sku_id, name, float(price), pack, barcode, cover, now, now))
            self._conn.commit()

    def list_sku(self):
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM feature f WHERE f.sku_id=s.sku_id) AS n_feat"
                " FROM sku s ORDER BY s.sku_id").fetchall()
        return [dict(r) for r in rows]

    def get_sku(self, sku_id):
        with self._lock:
            r = self._conn.execute("SELECT * FROM sku WHERE sku_id=?", (sku_id,)).fetchone()
        return dict(r) if r else None

    def delete_sku(self, sku_id):
        with self._lock:
            self._conn.execute("DELETE FROM feature WHERE sku_id=?", (sku_id,))
            self._conn.execute("DELETE FROM sku WHERE sku_id=?", (sku_id,))
            self._conn.commit()
            self._reload()

    # ---------- 特征 ----------
    # 入库策略（2026-11-30 精调）：不是“来一张收一张”，否则同一角度堆到十几张后
    # 该 SKU 的最高分被抬高，目录外商品也会被放进来。
    ADD_CAP_PER_SKU = 12       # 每个 SKU 最多保留多少条（12 条已在离线实验里验证：0 误放行）
    ADD_DUP_COS = 0.96         # 和已有样本几乎同一角度 → 不收
    ADD_CONFLICT_COS = 0.96    # 和别的 SKU 像到 0.96 → 疑似标错，不收并提示

    # 同分决胜头（2026-12-01 强化）：用库里的样本训一个 one-hot 岭回归，只在 kNN 判不出时用
    HEAD_LAMBDA = 1.0          # 岭回归系数（离线扫过 1/2/4，1 最稳）
    # 2026-12-03：换 v3b 检测器后重测，目录外“旺旺雪饼整箱”把头顶到 0.214/0.081，
    # 恰好从 0.20/0.08 的老门限钻过去；门限按新实测上移，救回来的真样本实测都 ≥0.229/0.089。
    HEAD_MIN_CONF = 0.22       # 头最高分下限（目录外商品实测 ≤0.214，正常商品 5% 分位 0.262）
    HEAD_MIN_MARGIN = 0.085    # 头 top1-top2 下限（目录外商品实测 ≤0.081）
    HEAD_MIN_SAMPLES = 3       # 该 SKU 少于 3 条样本时不信任头
    HEAD_MIN_KNN = 0.45        # kNN 分数太低的样本不救（避免把噪声硬拗成商品）

    # 近邻并列仲裁（2026-12-02）：同一件商品被两个"近重复 SKU"同时拉高分时，kNN 的 margin 天然很小，
    # 但头的结论往往是对的。只在 kNN 前两名几乎并列、且头非常确定时，允许头改判。
    HEAD_ARBITER_NEAR = 0.02   # kNN 前两名分差 ≤ 这个值才算"几乎并列"
    HEAD_ARBITER_CONF = 0.22   # 头最高分下限（目录外实测 ≤ 0.211）
    HEAD_ARBITER_MARGIN = 0.10 # 头 top1-top2 下限（目录外实测 ≤ 0.057，留了接近一倍余量）

    def add_feature(self, sku_id, vec, source="", cap=None, dup_cos=None,
                    conflict_cos=None, force=False):
        """入库并做质量控制，返回 {"status": added/duplicate/conflict/replaced, "sku_count", "total"}。

        - duplicate：同一 SKU 已有几乎同角度的样本（cos ≥ dup_cos），跳过；
        - conflict：最像的样本属于别的 SKU 且 cos ≥ conflict_cos，拒绝（多半是标错了）；
        - replaced：该 SKU 已有 cap 条，用新样本替换掉其中“最冗余”的一条，保持多样性；
        - added：正常追加。
        force=True 时跳过所有检查，按老逻辑直接追加（导入数据集用）。
        """
        vec = np.asarray(vec, np.float32).ravel()
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        if self.dim is None:
            self.dim = vec.size
            self._mat = np.zeros((0, self.dim), np.float32)
        if vec.size != self.dim:
            raise ValueError("特征维度不匹配: 期望 %d 实际 %d" % (self.dim, vec.size))
        cap = self.ADD_CAP_PER_SKU if cap is None else cap
        dup_cos = self.ADD_DUP_COS if dup_cos is None else dup_cos
        conflict_cos = self.ADD_CONFLICT_COS if conflict_cos is None else conflict_cos

        with self._lock:
            n = self._mat.shape[0]
            same_idx = [i for i in range(n) if self._sku_of_row[i] == sku_id]
            best_same = float((self._mat[same_idx] @ vec).max()) if same_idx else -1.0
            if not force:
                if best_same >= dup_cos:
                    return {"status": "duplicate", "sku_count": len(same_idx),
                            "total": n, "sim": round(best_same, 4)}
                others = [i for i in range(n) if self._sku_of_row[i] != sku_id]
                if others:
                    sims = self._mat[others] @ vec
                    j = int(np.argmax(sims))
                    if float(sims[j]) >= conflict_cos:
                        return {"status": "conflict", "sku_count": len(same_idx), "total": n,
                                "sim": round(float(sims[j]), 4),
                                "conflict_sku": self._sku_of_row[others[j]]}

            blob = vec.astype(np.float32).tobytes()
            if same_idx and len(same_idx) >= cap:
                # 找“最冗余”的旧样本：它到同 SKU 其它样本的最大相似度最高 → 换掉它
                sub = self._mat[same_idx]
                sim = sub @ sub.T
                np.fill_diagonal(sim, -1.0)
                redundancy = sim.max(axis=1)
                drop = same_idx[int(np.argmax(redundancy))]
                self._conn.execute(
                    "UPDATE feature SET vec=?, dim=?, source=?, created_at=? WHERE rowid=?",
                    (blob, int(vec.size), source, time.time(), self._row_ids[drop]))
                self._conn.commit()
                self._mat[drop] = vec
                self._head_A = None
                self._head_classes = None
                return {"status": "replaced", "sku_count": len(same_idx), "total": n}

            cur = self._conn.execute(
                "INSERT INTO feature(sku_id,vec,dim,source,created_at) VALUES(?,?,?,?,?)",
                (sku_id, blob, int(vec.size), source, time.time()))
            self._conn.commit()
            self._mat = np.vstack([self._mat, vec[None, :]])
            self._sku_of_row.append(sku_id)
            if not hasattr(self, "_row_ids"):
                self._row_ids = []
            self._row_ids.append(int(cur.lastrowid))
            self._head_A = None
            self._head_classes = None
            return {"status": "added", "sku_count": len(same_idx) + 1, "total": n + 1}

    def feature_count(self):
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM feature").fetchone()[0])

    def count_feature_of(self, sku_id):
        with self._lock:
            return int(self._conn.execute(
                "SELECT COUNT(*) FROM feature WHERE sku_id=?", (sku_id,)).fetchone()[0])

    # ---------- 同分决胜头（线性分类器） ----------
    def _ensure_head(self):
        """用当前库矩阵训 one-hot 岭回归：A = (K + λI)^-1 Y，K 是样本间余弦 Gram。

        预测时 scores = sims @ A，只需要“查询到每个库样本的余弦”，不用再算 7552 维矩阵乘，
        端侧照抄这套流程即可（Android 里同样只做 sims @ A）。
        """
        if self._head_A is not None:
            return self._head_A, self._head_classes
        n = self._mat.shape[0]
        if n < 2:
            self._head_A, self._head_classes = None, None
            return None, None
        classes = sorted(set(self._sku_of_row))
        Y = np.zeros((n, len(classes)), np.float64)
        for i, s in enumerate(self._sku_of_row):
            Y[i, classes.index(s)] = 1.0
        K = self._mat.astype(np.float64) @ self._mat.astype(np.float64).T
        A = np.linalg.solve(K + self.HEAD_LAMBDA * np.eye(n), Y)
        self._head_A = A.astype(np.float32)
        self._head_classes = classes
        return self._head_A, self._head_classes

    # ---------- 比对 ----------
    def match(self, query, topk=5, threshold=0.62, min_votes=2, margin_min=0.03,
              margin_high_score=1.0, margin_high=0.0,
              margin_low_score=0.78, margin_low=0.05):
        """返回 {sku_id, name, score, votes, margin, candidates}；未通过阈值/领先幅度时 status='unknown'。

        margin_min：top1 分数必须领先 top2 至少这么多，否则说明“几个 SKU 长得一样”，
        宁可判 unknown 让用户确认，也不要把最像的那个直接入单。
        margin_high_score / margin_high：如果 top1 分数已经很高（≥ margin_high_score），
        可以放宽到 margin_high 的领先幅度就放行（默认关闭，需实测串货率后再开）。
        margin_low_score / margin_low：分数不高时（< margin_low_score）要求更大的领先幅度。
        线上压测发现：伊利整箱→安慕希 0.777/0.031、旺旺雪饼箱→好丽友 0.647/0.039 这类
        “长得像的目录外商品”会以 0.03~0.04 的微弱领先被放行，等于扣错钱；而真商品
        分数普遍在 0.80 以上，所以让“低分”这一档多让出一点领先幅度，代价最小。
        """
        q = np.asarray(query, np.float32).ravel()
        q = q / (np.linalg.norm(q) + 1e-8)
        with self._lock:
            if self._mat.shape[0] == 0:
                return {"status": "unknown", "reason": "特征库为空", "candidates": []}
            sims = self._mat @ q                                  # (N,)
            order = np.argsort(-sims)[: max(topk, 1)]
            hits = [(self._sku_of_row[i], float(sims[i])) for i in order]

        # 每个 SKU 在「全库」里的最高分：不能只看 top-k 窗口，否则 top-k 被同一 SKU 占满时
        # 第二名的分数会算成 0，margin 虚高，目录外商品（如元气森林 vs 脉动）会被直接放行。
        with self._lock:
            sku_max = {}
            for i, s in enumerate(self._sku_of_row):
                v = float(sims[i])
                if v > sku_max.get(s, -1.0):
                    sku_max[s] = v
            full = sorted(sku_max.items(), key=lambda kv: -kv[1])

        # top-m 投票：同一 SKU 在 top 命中里出现的次数
        agg = {}
        for sku_id, s in hits:
            a = agg.setdefault(sku_id, {"sku_id": sku_id, "score": 0.0, "votes": 0, "sims": []})
            a["votes"] += 1
            a["sims"].append(s)
            a["score"] = max(a["score"], s)
        # 分数统一换成全库口径，避免窗口内算分和窗口外排名不一致
        for a in agg.values():
            a["score"] = sku_max.get(a["sku_id"], a["score"])
        cands = sorted(agg.values(), key=lambda x: (-x["score"], -x["votes"]))
        for c in cands:
            meta = self.get_sku(c["sku_id"]) or {}
            c["name"] = meta.get("name", c["sku_id"])
            c["price"] = meta.get("price", 0)
            c["pack"] = meta.get("pack", "")

        best = cands[0]
        # margin 用全库 SKU 排名算：top1 SKU 的最高分 - 第二 SKU 的最高分
        second = full[1][1] if len(full) > 1 else 0.0
        margin = best["score"] - second
        # 分数不高时提高领先幅度要求：同分近邻里选“最像的那个”很容易是隔壁 SKU
        need_margin = margin_min
        if margin_min > 0 and best["score"] < margin_low_score:
            need_margin = max(margin_min, margin_low)
        passed = best["score"] >= threshold
        if passed and need_margin > 0 and margin < need_margin:
            # 分不出高下，不给结论；除非分数已经高到“基本确定是这件”
            if not (best["score"] >= margin_high_score and margin >= margin_high):
                passed = False
        if min_votes > 1 and best["votes"] < min_votes:
            # 只命中一次但分数很高时仍然接受（单商品近距离拍摄的常见情况）
            passed = best["score"] >= max(threshold, 0.8) and margin >= need_margin

        # ---- 同分决胜：kNN 判不出，但线性头非常肯定 → 放行 ----
        # (a) 头与 kNN 第一名一致；(b) kNN 前两名几乎并列时，采用头的改判（近邻并列仲裁）
        via = "knn"
        head_conf = head_margin = 0.0
        chosen = best
        if not passed and best["score"] >= self.HEAD_MIN_KNN:
            A, classes = self._ensure_head()
            if A is not None:
                hs = sims @ A
                o = np.argsort(-hs)
                h_sku = classes[int(o[0])]
                head_conf = float(hs[o[0]])
                head_margin = float(hs[o[0]] - hs[o[1]])
                sku_n = sum(1 for s in self._sku_of_row if s == h_sku)
                agree = (h_sku == best["sku_id"] and sku_n >= self.HEAD_MIN_SAMPLES
                         and head_conf >= self.HEAD_MIN_CONF
                         and head_margin >= self.HEAD_MIN_MARGIN)
                top2 = [full[0][0], full[1][0]] if len(full) > 1 else [full[0][0]]
                near_tie = best["score"] - sku_max.get(h_sku, 0.0) <= self.HEAD_ARBITER_NEAR
                override = (h_sku in top2 and near_tie and sku_n >= self.HEAD_MIN_SAMPLES
                            and head_conf >= self.HEAD_ARBITER_CONF
                            and head_margin >= self.HEAD_ARBITER_MARGIN)
                if agree:
                    passed = True
                    via = "head"
                elif override:
                    passed = True
                    via = "arbiter"
                    meta = self.get_sku(h_sku) or {}
                    others = [v for k, v in sku_max.items() if k != h_sku]
                    chosen = {"sku_id": h_sku, "name": meta.get("name", h_sku),
                              "price": meta.get("price", 0), "pack": meta.get("pack", ""),
                              "score": sku_max.get(h_sku, best["score"]),
                              "votes": max(1, best["votes"])}
                    margin = chosen["score"] - (max(others) if others else 0.0)

        return {
            "status": "matched" if passed else "unknown",
            "via": via,
            "sku_id": chosen["sku_id"],
            "name": chosen["name"],
            "price": chosen["price"],
            "pack": chosen["pack"],
            "score": round(chosen["score"], 4),
            "margin": round(margin, 4),
            "head_conf": round(head_conf, 4),
            "head_margin": round(head_margin, 4),
            "votes": chosen["votes"],
            "candidates": [{**c, "score": round(c["score"], 4)} for c in cands[:3]],
        }

    # ---------- 订单 ----------
    def save_order(self, order_id, total, payload):
        with self._lock:
            self._conn.execute("INSERT INTO orders(order_id,total,payload,created_at) VALUES(?,?,?,?)",
                               (order_id, float(total), json.dumps(payload, ensure_ascii=False),
                                time.time()))
            self._conn.commit()

    def list_orders(self, limit=20):
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM orders ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d["payload"])
            out.append(d)
        return out


class TrackCache:
    """基于追踪 id 的特征缓存：同一目标的连续帧不重复查库（PPT 6.2）。"""

    def __init__(self, ttl=2.0):
        self.ttl = ttl
        self._d = {}

    def get(self, track_id, iou_fn=None, bbox=None):
        if not track_id:
            return None
        item = self._d.get(track_id)
        if not item:
            return None
        if time.time() - item["t"] > self.ttl:
            self._d.pop(track_id, None)
            return None
        if bbox is not None and iou_fn is not None:
            if iou_fn(item["bbox"], bbox) < 0.6:
                return None
        return item["result"]

    def put(self, track_id, bbox, result):
        if track_id:
            self._d[track_id] = {"t": time.time(), "bbox": bbox, "result": result}

    def clear(self):
        self._d.clear()


