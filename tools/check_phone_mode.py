# -*- coding: utf-8 -*-
"""在打包版 exe 上验证：HTTPS 手机扫码卡片 + 实时识别。"""
import json
from playwright.sync_api import sync_playwright
import importlib.util

spec = importlib.util.spec_from_file_location("m", "tools/make_live_demo_video.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
cam = m.CAMERA.replace("__ASSETS__", json.dumps(m.build_assets()))

with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    ctx = b.new_context(viewport={"width": 900, "height": 1100}, ignore_https_errors=True)
    pg = ctx.new_page()
    pg.add_init_script(cam)
    pg.goto("https://127.0.0.1:8443", wait_until="load")
    pg.wait_for_timeout(3000)
    print("phone card:", pg.evaluate("() => !document.querySelector('#phone-card').classList.contains('hidden')"))
    print("qr:", pg.evaluate("() => document.querySelector('#phone-qr').getAttribute('src')"))
    pg.evaluate("() => window.__cam.show([0,1,2])")
    pg.wait_for_timeout(7000)
    print("live:", pg.evaluate("() => ({cart: window.__sm.state.cart.length, fps: document.querySelector('#live-fps').textContent, stat: document.querySelector('#statline').textContent})"))
    pg.screenshot(path="docs/demo/frames_live/exe_phone_mode.png", full_page=False)
    b.close()
