# -*- coding: utf-8 -*-
import json
from playwright.sync_api import sync_playwright
import importlib.util

spec = importlib.util.spec_from_file_location("m", "tools/make_live_demo_video.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
cam = m.CAMERA.replace("__ASSETS__", json.dumps(m.build_assets()))

with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    pg = b.new_context(viewport={"width": 600, "height": 1000}).new_page()
    pg.add_init_script(cam)
    pg.goto("http://127.0.0.1:8000", wait_until="load")
    pg.wait_for_timeout(2500)
    pg.evaluate("() => window.__cam.show([0,1,2])")
    pg.wait_for_timeout(7000)
    print("exe page live:", pg.evaluate("() => ({cart: window.__sm.state.cart.length, qty: window.__sm.state.cart.reduce((s,c)=>s+c.qty,0), fps: document.querySelector('#live-fps').textContent})"))
    pg.screenshot(path="docs/demo/frames_live/exe_live_check.png")
    b.close()
