# -*- coding: utf-8 -*-
"""截取商品库页面（含新注册的 4 个实拍商品）。"""
import asyncio
import os

from playwright.async_api import async_playwright

OUT = r"C:\Users\芦靖琪\Desktop\智慧商超\docs\screenshots\商品库_实拍商品.png"


async def main():
    async with async_playwright() as pw:
        b = await pw.chromium.launch()
        page = await b.new_page(viewport={"width": 430, "height": 1000}, device_scale_factor=2)
        await page.goto("http://127.0.0.1:8000/", wait_until="load")
        await page.wait_for_timeout(2500)
        await page.click('button.tab[data-view="sku"]')
        await page.wait_for_timeout(1500)
        # 滚到新商品位置（列表末尾）
        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        await page.wait_for_timeout(1200)
        names = await page.eval_on_selector_all(".sku-card .sku-name, .sku-name", "els => els.map(e => e.textContent.trim())")
        print("cards", len(names))
        print([n for n in names if "牛乳" in n or "手帕" in n or "维达" in n])
        await page.screenshot(path=OUT, full_page=True)
        print("saved", OUT)
        await b.close()


asyncio.run(main())
