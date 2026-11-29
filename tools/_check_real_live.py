# -*- coding: utf-8 -*-
"""用 canvas 模拟摄像头，把一张实拍商品图喂给实时识别页，检查是否只入单 1 件。"""
import asyncio
import base64
import os
import sys

from playwright.async_api import async_playwright

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
IMG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "real_products", "相印手帕纸.jpg")
OUT = os.path.join(ROOT, "docs", "screenshots", "实拍_实时入单检查.png")


def data_url(p):
    with open(p, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


CAMERA = """
(() => {
  const src = "%s";
  const CW = 1280, CH = 720;
  const cv = document.createElement('canvas');
  cv.width = CW; cv.height = CH;
  const ctx = cv.getContext('2d');
  const im = new Image();
  let ready = false;
  im.onload = () => { ready = true; };
  im.src = src;
  function draw() {
    ctx.fillStyle = '#2b2620';
    ctx.fillRect(0, 0, CW, CH);
    if (ready) {
      const h = CH * 0.86, w = im.width * (h / im.height);
      const bob = Math.sin(performance.now() / 900) * 2;
      ctx.drawImage(im, (CW - w) / 2, (CH - h) / 2 + bob, w, h);
    }
  }
  setInterval(draw, 60);
  const stream = cv.captureStream(12);
  if (navigator.mediaDevices) navigator.mediaDevices.getUserMedia = async () => stream;
})();
""" % data_url(IMG)


async def main():
    async with async_playwright() as pw:
        b = await pw.chromium.launch()
        page = await b.new_page(viewport={"width": 430, "height": 1000}, device_scale_factor=2)
        await page.add_init_script(CAMERA)
        frames = []

        async def on_resp(r):
            if "/api/detect" in r.url and r.status == 200:
                try:
                    frames.append(await r.json())
                except Exception:
                    pass

        page.on("response", on_resp)
        await page.goto("http://127.0.0.1:8000/", wait_until="load")
        await page.wait_for_timeout(26000)
        best = max(frames, key=lambda f: len(f.get("items", []))) if frames else {}
        print("--- 单帧最多检出 ---", len(best.get("items", [])))
        for it in best.get("items", []):
            print("   ", it["status"], it.get("name"), round(it.get("score", 0), 3), it["bbox"])
        items = await page.inner_text("#item-list")
        total = await page.inner_text("#total")
        stat = await page.inner_text("#live-fps") if await page.query_selector("#live-fps") else ""
        print("--- 入单内容 ---")
        print(items.strip())
        print("合计", total)
        print("状态", stat)
        await page.screenshot(path=OUT, full_page=False)
        print("saved", OUT)
        await b.close()


asyncio.run(main())
