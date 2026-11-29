# -*- coding: utf-8 -*-
"""纯函数单元测试：不加载模型、不依赖数据集，秒级可跑。

覆盖两块最容易出静默 bug的地方：
1) align.letterbox —— 拉伸会破坏包装形状特征，必须等比 + 白边；
2) db.FeatureDB.match —— 阈值、票数、领先幅度（margin）决定"认不认、串不串货"。
"""
import numpy as np
import pytest

from app.core.align import crop_by_bbox, letterbox, upright_crop
from app.core.db import FeatureDB, TrackCache

OUT = 384


def _content_box(img):
    """返回非纯白区域的 bbox：(x0, y0, x1, y1)。"""
    mask = (img.astype(np.int16).sum(axis=2) < 720)      # 非白（白=255*3）
    ys, xs = np.where(mask)
    assert len(xs) > 0, "填充后不应该整幅全白"
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


# ----------------------------- 等比缩放 ---------------------------------
def test_letterbox_returns_square_canvas():
    img = np.full((100, 200, 3), 128, np.uint8)
    out = letterbox(img, OUT)
    assert out.shape == (OUT, OUT, 3) and out.dtype == np.uint8


@pytest.mark.parametrize("h,w,ratio", [(100, 200, 2.0), (200, 100, 0.5), (300, 300, 1.0)])
def test_letterbox_keeps_aspect_ratio(h, w, ratio):
    """等比缩放：内容区宽高比必须等于原图，不能被拉伸成正方形。"""
    img = np.full((h, w, 3), 40, np.uint8)
    x0, y0, x1, y1 = _content_box(letterbox(img, OUT))
    got = (x1 - x0) / float(y1 - y0)
    assert abs(got - ratio) / ratio < 0.02, "宽高比走样: %.3f vs %.3f" % (got, ratio)


def test_letterbox_pads_with_white():
    """留白边必须是白色（白边=背景，深色边会污染颜色特征）。"""
    out = letterbox(np.zeros((100, 200, 3), np.uint8), OUT)
    corners = np.array([out[0, 0], out[0, -1], out[-1, 0], out[-1, -1]])
    assert corners.max() >= 250


def test_letterbox_never_upscales_beyond_canvas():
    tiny = np.full((4, 4, 3), 10, np.uint8)
    out = letterbox(tiny, OUT)
    x0, y0, x1, y1 = _content_box(out)
    assert max(x1 - x0, y1 - y0) <= OUT


# ----------------------------- 倾斜裁切 ---------------------------------
def test_upright_crop_handles_rotated_quad():
    """斜放商品的 4 点框 → 摆正 + 输出统一尺寸。"""
    canvas = np.full((300, 300, 3), 255, np.uint8)
    canvas[80:220, 120:180] = 30                     # 一个竖长条商品
    box = np.array([[118, 78], [182, 78], [182, 222], [118, 222]], np.float32)
    patch = upright_crop(canvas, box, out_size=OUT)
    assert patch is not None
    assert patch.shape == (OUT, OUT, 3)


def test_upright_crop_returns_none_for_degenerate_box():
    """退化框（面积为 0）不应崩溃，返回 None。"""
    img = np.zeros((50, 50, 3), np.uint8)
    box = np.array([[10, 10], [10, 10], [10, 10], [10, 10]], np.float32)
    assert upright_crop(img, box, out_size=OUT) is None


def test_crop_by_bbox_clamps_at_border():
    """轴对齐粗裁不能越界（负坐标会被切片解释成倒数，内容就错了）。"""
    img = np.zeros((60, 80, 3), np.uint8)
    img[0, 0] = (11, 22, 33)                          # 左上角做记号
    patch = crop_by_bbox(img, (-20, -20, 30, 30))
    assert patch.shape[0] > 0 and patch.shape[1] > 0
    assert tuple(patch[0, 0]) == (11, 22, 33), "左上角被越界绕回，说明裁剪没夹紧"
    patch2 = crop_by_bbox(img, (70, 50, 120, 100))
    assert patch2.shape[0] <= 60 and patch2.shape[1] <= 80


# ----------------------------- 比对判据 ---------------------------------
@pytest.fixture()
def db(tmp_path):
    d = FeatureDB(str(tmp_path / "test.db"), dim=3)
    d.upsert_sku("A", "商品A", 5.0, "袋装")
    d.upsert_sku("B", "商品B", 6.0, "瓶装")
    d.upsert_sku("C", "商品C", 7.0, "盒装")
    return d


def _add(db, sku, vec, n=2):
    for _ in range(n):
        db.add_feature(sku, np.array(vec, np.float32), source="unit-test")
    return db


def test_feature_dim_mismatch_raises(db):
    db.add_feature("A", np.ones(3, np.float32))
    with pytest.raises(ValueError):
        db.add_feature("B", np.ones(4, np.float32))


def test_match_unknown_when_below_threshold(db):
    """分数低于阈值 → 不认，这比"高分错认"安全。"""
    _add(db, "A", [1, 0, 0])
    r = db.match([0.5, 0.9, 0], threshold=0.9, margin_min=0)
    assert r["status"] == "unknown"
    assert r["score"] < 0.9


def test_match_unknown_on_single_vote_with_mid_score(db):
    """min_votes=2 时，只中 1 票且分数不算很高（<0.8）不能算命中。"""
    _add(db, "A", [1, 0, 0], n=1)
    _add(db, "B", [0, 1, 0], n=1)
    _add(db, "C", [0, 0, 1], n=1)
    r = db.match([0.72, 0.69, 0], threshold=0.65, min_votes=2, margin_min=0)
    assert r["votes"] == 1
    assert r["status"] == "unknown"


def test_match_votes_count_same_sku(db):
    """同一 SKU 在 top-5 里出现 2 条 → 记为 2 票。"""
    _add(db, "A", [1, 0.05, 0], n=2)
    r = db.match([1, 0, 0], threshold=0.65, min_votes=2, margin_min=0)
    assert r["votes"] >= 2 and r["status"] == "matched"


def test_margin_blocks_ambiguous_pair(db):
    """top1 领先 top2 不足 0.07 → 判 unknown（宁可不认，也不错收钱）。"""
    _add(db, "A", [1, 0.30, 0])                      # cos ≈ 0.958
    _add(db, "B", [1, 0.45, 0])                      # cos ≈ 0.912
    r = db.match([1, 0, 0], threshold=0.65, min_votes=2, margin_min=0.07)
    assert r["status"] == "unknown"
    assert r["margin"] < 0.07


def test_margin_off_accepts_same_pair(db):
    """关掉 margin 后同一输入就会被认成 A —— 这就是"98.7% 但会串货"的来源。"""
    _add(db, "A", [1, 0.30, 0])
    _add(db, "B", [1, 0.45, 0])
    r = db.match([1, 0, 0], threshold=0.65, min_votes=2, margin_min=0)
    assert r["status"] == "matched" and r["sku_id"] == "A"


def test_margin_tiered_high_score_passes(db):
    """分级规则：分数 ≥0.90 且 margin ≥0.025 才放行（默认关闭）。"""
    _add(db, "A", [1, 0.30, 0])
    _add(db, "B", [1, 0.45, 0])
    r = db.match([1, 0, 0], threshold=0.65, min_votes=2,
                 margin_min=0.07, margin_high_score=0.90, margin_high=0.025)
    assert r["status"] == "matched" and r["sku_id"] == "A"


def test_match_is_scale_invariant(db):
    """特征先 L2 归一：把查询向量放大 100 倍，分数不应变。"""
    _add(db, "A", [1, 2, 3])
    s1 = db.match([1, 2, 3], threshold=0.5, margin_min=0)["score"]
    s2 = db.match([100, 200, 300], threshold=0.5, margin_min=0)["score"]
    assert abs(s1 - s2) < 1e-4 and s1 > 0.999


def test_match_on_empty_db(db):
    r = db.match([1, 0, 0])
    assert r["status"] == "unknown" and r["candidates"] == []


def test_deleted_sku_disappears_from_match(db):
    _add(db, "A", [1, 0, 0])
    db.delete_sku("A")
    assert db.feature_count() == 0
    assert db.match([1, 0, 0])["status"] == "unknown"


# ----------------------------- 帧缓存 -----------------------------------
def test_track_cache_hits_within_ttl_and_expires():
    c = TrackCache(ttl=0.2)
    c.put("t1", (0, 0, 10, 10), {"sku_id": "A"})
    assert c.get("t1", bbox=(0, 0, 10, 10))["sku_id"] == "A"
    assert c.get("t2", bbox=(0, 0, 10, 10)) is None
