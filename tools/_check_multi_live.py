# -*- coding: utf-8 -*-
"""多商品回归：画面里同时放 3 件合成商品（可乐/乐事/蒙牛），检查仍入单 3 件 ¥21.30。"""
import asyncio
import base64
import json
import os

from playwright.async_api import async_playwright

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
ASSET = os.path.join(ROOT, "docs", "demo", "live_assets")
META = json.load(open(os.path.join(ASSET, "meta.json"), encoding="utf-8"))


def data_url(name):
    with open(os.path.join(ASSET, name), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


ITEMS = [("SKU008", 330), ("SKU001", 340), ("SKU004", 360)]
ASSETS = [{"src": data_url(META[k]["file"]), "h": h} for k, h in ITEMS]

CAMERA = """
(() => {
  const A = %s;
  const BG = "%s";
  const CW = 1280, CH = 720;
  const cv = document.createElement('canvas');
  cv.width = CW; cv.height = CH;
  const ctx = cv.getContext('2d');
  const bg = new Image(); bg.src = BG;
  const items = A.map((it) => { const im = new Image(); im.src = it.src; return { im, h: it.h }; });
  function draw() {
    ctx.fillStyle = '#20241f';
    ctx.fillRect(0, 0, CW, CH);
    if (bg.complete) ctx.drawImage(bg, 0, 0, CW, CH);
    const xs = [0.24, 0.5, 0.76];
    items.forEach((it, k) => {
      if (!it.im.complete) return;
      const h = it.h, w = it.im.width * (h / it.im.height);
      ctx.drawImage(it.im, CW * xs[k] - w / 2, CH * 0.9 - h, w, h);
    });
  }
  setInterval(draw, 60);
  const stream = cv.captureStream(12);
  if (navigator.mediaDevices) navigator.mediaDevices.getUserMedia = async () => stream;
})();
""" % (json.dumps(ASSETS), data_url("bg.jpg"))


async def main():
    async with async_playwright() as pw:
        b = await pw.chromium.launch()
        page = await b.new_page(viewport={"width": 430, "height": 1000})
        await page.add_init_script(CAMERA)
        url = "http://127.0.0.1:8000/?nodup=1" if "--nodup" in __import__("sys").argv else "http://127.0.0.1:8000/"
        await page.goto(url, wait_until="load")
        await page.wait_for_timeout(22000)
        items = await page.inner_text("#item-list")
        total = await page.inner_text("#total")
        print(items.strip())
        print("合计", total)
        await page.screenshot(path=os.path.join(ROOT, "docs", "screenshots", "多商品回归.png"))
        await b.close()


asyncio.run(main())
