# -*- coding: utf-8 -*-
import json
from playwright.sync_api import sync_playwright
import importlib.util

spec = importlib.util.spec_from_file_location("m", "tools/make_live_demo_video.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
cam = m.CAMERA.replace("__ASSETS__", json.dumps(m.build_assets()))

with sync_playwright() as p:
    b = p.chromium.launch(headless=True, args=["--force-device-scale-factor=1", "--lang=zh-CN", "--hide-scrollbars"])
    ctx = b.new_context(viewport={"width": 600, "height": 1000}, device_scale_factor=1, locale="zh-CN")
    pg = ctx.new_page()
    pg.add_init_script(cam)
    pg.goto("http://127.0.0.1:8000", wait_until="load")
    pg.wait_for_function("() => (document.querySelector('#status-text')?.textContent || '').includes('GPU')", timeout=60000)
    print("gpu ok")
    pg.wait_for_function("() => { const v = document.querySelector('#live-video'); const c = document.querySelector('#live-cover'); return v && v.videoWidth > 0 && c.classList.contains('hidden'); }", timeout=30000)
    print("camera ok")
    pg.evaluate(m.OVERLAY)
    pg.evaluate("t => window.__cap(t)", "x")
    pg.evaluate("() => window.__cam.show([])")
    pg.wait_for_timeout(1000)
    pg.evaluate("() => window.__cam.show([0])")
    pg.wait_for_timeout(5000)
    print(pg.evaluate("() => ({cart: window.__sm.state.cart.length, frames: window.__sm.live.frames, tracks: window.__sm.live.tracks.length})"))
    b.close()
