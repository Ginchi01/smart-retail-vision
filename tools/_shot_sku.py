# -*- coding: utf-8 -*-
"""打开商品库页并截图（给交付/答辩用）。"""
import asyncio
import os
from playwright.async_api import async_playwright

ROOT = r"C:\Users\芦靖琪\Desktop\智慧商超"
OUT = os.path.join(ROOT, "docs", "screenshots", "商品库_28SKU.png")


async def main():
    async with async_playwright() as pw:
        b = await pw.chromium.launch()
        page = await b.new_page(viewport={"width": 430, "height": 1000}, device_scale_factor=2)
        await page.goto("http://127.0.0.1:8000/", wait_until="load")
        await page.wait_for_timeout(2500)
        await page.get_by_text("商品", exact=True).last.click()
        await page.wait_for_timeout(3000)
        await page.screenshot(path=OUT, full_page=False)
        txt = await page.inner_text("body")
        print("含铂金:", "铂金" in txt, "| 含 SKU031:", "SKU031" in txt)
        print("saved", OUT)
        await b.close()


asyncio.run(main())
