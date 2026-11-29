# -*- coding: utf-8 -*-
"""验证 HTTPS + 手机扫码 + 实时识别链路（本机自测）。"""
import json
from playwright.sync_api import sync_playwright
import importlib.util

spec = importlib.util.spec_from_file_location("m", "tools/make_live_demo_video.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
cam = m.CAMERA.replace("__ASSETS__", json.dumps(m.build_assets()))

URL = "https://127.0.0.1:8444"

with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    ctx = b.new_context(viewport={"width": 900, "height": 1000}, ignore_https_errors=True)
    pg = ctx.new_page()
    pg.add_init_script(cam)
    pg.goto(URL, wait_until="load")
    pg.wait_for_timeout(3000)
    print("phone card visible:", pg.evaluate("() => !document.querySelector('#phone-card').classList.contains('hidden')"))
    print("qr src:", pg.evaluate("() => document.querySelector('#phone-qr').getAttribute('src')"))
    pg.evaluate("() => window.__cam.show([0,1,2])")
    pg.wait_for_timeout(6000)
    print("live:", pg.evaluate("() => ({cart: window.__sm.state.cart.length, fps: document.querySelector('#live-fps').textContent})"))
    pg.screenshot(path="docs/demo/frames_live/phone_qr_check.png", full_page=False)
    ctx.close()
    b.close()
