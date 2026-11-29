"""端到端冒烟测试：健康检查 → 识别 → 结算 → 订单查询，一条命令验完整链路。

用法：python tools/smoke_test.py [场景图路径] [服务地址]
"""
import json
import os
import sys

import requests

BASE = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "dataset", "test", "scene_003.png")


def ok(msg):
    print("[PASS] " + msg)


def fail(msg):
    print("[FAIL] " + msg)
    sys.exit(1)


def main():
    # 1. 健康检查
    h = requests.get(BASE + "/api/health", timeout=30).json()
    if not h.get("ok"):
        fail("服务未就绪")
    ok("服务在线 · %s · %d 个商品 · %d 条特征 · 阈值 %.2f"
       % (h["device"], h["sku_count"], h["feature_count"], h["threshold"]))

    # 2. 识别
    if not os.path.exists(IMG):
        fail("测试图不存在：" + IMG)
    with open(IMG, "rb") as f:
        r = requests.post(BASE + "/api/recognize", files={"image": f}, timeout=120).json()
    if not r.get("ok"):
        fail("识别失败：" + str(r.get("msg")))
    ok("识别 %d 件 · 命中 %d · 未知 %d · 耗时 %.3fs"
       % (r["count"], r["matched"], r["unknown"], r["elapsed"]))
    if r["count"] == 0:
        fail("没有检测到任何商品")

    cart, expect = [], 0.0
    for it in r["items"]:
        tag = it["name"] if it["status"] == "matched" else "未知商品"
        print("       · %-18s ¥%-5.2f 相似度 %.4f  票数 %s"
              % (tag, it["price"] or 0, it["score"] or 0, it.get("votes")))
        if it["status"] == "matched":
            cart.append({"sku_id": it["sku_id"], "name": it["name"],
                         "price": it["price"], "qty": 1})
            expect += it["price"]

    # 3. 结算（每件 ×1，可把第一件改成 ×2 验证小计）
    if not cart:
        fail("购物车为空，无法验证结算")
    res = requests.post(BASE + "/api/checkout", json={"items": cart}, timeout=60).json()
    if not res.get("ok"):
        fail("结算失败：" + str(res.get("msg")))
    ok("结算成功 · 订单 %s · 应收 ¥%.2f" % (res["order_id"], res["total"]))
    if abs(res["total"] - round(expect, 2)) > 0.011:
        fail("金额不符：期望 %.2f，实际 %.2f" % (expect, res["total"]))

    # 4. 订单回查
    o = requests.get(BASE + "/api/orders", timeout=30).json()
    ids = [x.get("order_id") for x in o.get("items", [])]
    if res["order_id"] not in ids:
        fail("订单未写库：" + res["order_id"])
    ok("订单已落库 · 共 %d 条历史订单" % len(ids))

    print("\n全部通过：识别 → 结算 → 订单，端到端链路正常。")


if __name__ == "__main__":
    main()
