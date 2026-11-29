# -*- coding: utf-8 -*-
"""抓取实时识别页每帧 /api/detect 的框，用于调试碎片合并规则。"""
import asyncio
import base64
import json
import os
import sys

from playwright.async_api import async_playwright

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
IMG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "real_products", "光明鲜牛奶.jpg")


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
      ctx.drawImage(im, (CW - w) / 2, (CH - h) / 2, w, h);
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
        page = await b.new_page(viewport={"width": 430, "height": 1000})
        frames = []

        async def on_resp(r):
            if "/api/detect" in r.url and r.status == 200:
                try:
                    j = await r.json()
                    frames.append(j)
                except Exception:
                    pass

        page.on("response", on_resp)
        await page.add_init_script(CAMERA)
        await page.goto("http://127.0.0.1:8000/", wait_until="load")
        await page.wait_for_timeout(14000)
        print("frames", len(frames))
        best = max(frames, key=lambda f: len(f.get("items", []))) if frames else {}
        print("max items", len(best.get("items", [])), "size", best.get("w"), best.get("h"))
        for it in best.get("items", []):
            print("   ", it["status"], it.get("name"), round(it.get("score", 0), 3), it["bbox"])
        print("counts", [len(f.get("items", [])) for f in frames[:40]])
        await page.screenshot(path=os.path.join(ROOT, "docs", "screenshots", "dbg_camera.png"))
        await b.close()


asyncio.run(main())
