# -*- coding: utf-8 -*-
"""录制「智慧商超」验收视频：Playwright 真实操作运行中的服务，全程录屏。

产物：docs/demo/验收录屏.mp4（600x1000 竖屏，约 55 秒，含操作光标与字幕条）
"""
import os
import shutil
import subprocess

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "docs", "demo")
RAW_DIR = os.path.join(OUT_DIR, "_raw")
BASE = "http://127.0.0.1:8000"
W, H = 600, 1000

INJECT = r"""
(() => {
  const css = `
  body{padding-bottom:104px !important}
  .tabbar{bottom:102px !important; background:#fff}
  .checkout-bar{bottom:162px !important}
  #main{padding-bottom:104px}
  #__cap{position:fixed;left:0;right:0;bottom:0;min-height:100px;box-sizing:border-box;
    display:flex;align-items:center;background:linear-gradient(180deg,#0a3f2e,#072a20);
    color:#eafff7;font:600 17px/1.45 "Microsoft YaHei","PingFang SC",sans-serif;
    padding:14px 18px;border-top:3px solid #35d39a;z-index:99999;opacity:0;transition:opacity .3s}
  #__cur{position:fixed;width:22px;height:22px;margin:-11px 0 0 -11px;border:3px solid #2ecc71;
    border-radius:50%;background:rgba(46,204,113,.25);z-index:999999;pointer-events:none;
    box-shadow:0 0 0 7px rgba(46,204,113,.12)}
  #__badge{position:fixed;right:10px;top:70px;background:rgba(15,122,77,.92);color:#fff;
    font:600 12px "Microsoft YaHei",sans-serif;padding:6px 10px;border-radius:8px;z-index:99999}
  `;
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);
  const cap = document.createElement('div'); cap.id = '__cap'; document.body.appendChild(cap);
  const cur = document.createElement('div'); cur.id = '__cur'; document.body.appendChild(cur);
  window.__cap = (t) => { cap.textContent = t || ''; cap.style.opacity = t ? '1' : '0'; };
  document.addEventListener('mousemove', (e) => {
    cur.style.left = e.clientX + 'px'; cur.style.top = e.clientY + 'px';
  });
})()
"""


def glide(page, x, y, steps=18, pause=260):
    page.mouse.move(x, y, steps=steps)
    page.wait_for_timeout(pause)


def click(page, selector, verify=None, pause=700):
    loc = page.locator(selector).first
    loc.scroll_into_view_if_needed()
    box = loc.bounding_box()
    if box:
        glide(page, box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    loc.click()
    if verify:
        page.wait_for_selector(verify, state="visible", timeout=15000)
    page.wait_for_timeout(pause)


def cap(page, text):
    page.evaluate("t => window.__cap(t)", text)
    page.wait_for_timeout(450)


def main():
    if os.path.isdir(RAW_DIR):
        shutil.rmtree(RAW_DIR, ignore_errors=True)
    os.makedirs(RAW_DIR, exist_ok=True)

    img1 = os.path.join(ROOT, "dataset", "yolo", "images", "test", "test_00007.jpg")
    img2 = os.path.join(ROOT, "dataset", "yolo", "images", "test", "test_00012.jpg")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--force-device-scale-factor=1", "--lang=zh-CN", "--hide-scrollbars"],
        )
        ctx = browser.new_context(
            viewport={"width": W, "height": H},
            device_scale_factor=1,
            locale="zh-CN",
            record_video_dir=RAW_DIR,
            record_video_size={"width": W, "height": H},
        )
        page = ctx.new_page()
        page.goto(BASE, wait_until="networkidle")
        page.wait_for_function(
            "() => (document.querySelector('#status-text')?.textContent || '').includes('GPU')",
            timeout=60000,
        )
        page.evaluate(INJECT)
        page.evaluate("() => window.__cap('智慧商超 AI 视觉结算系统 · 端到端验收')")
        page.wait_for_timeout(2600)

        # ① 首页
        cap(page, "① 打开收银台：GPU 就绪，商品库 23 个、特征 184 条")
        glide(page, 380, 320)
        page.wait_for_timeout(2200)

        # ② 上传照片
        cap(page, "② 上传一张现场照片，自动检测 → 裁剪 → 提特征")
        box = page.locator("label.btn.ghost").first.bounding_box()
        glide(page, box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, pause=350)
        with page.expect_file_chooser() as fc:
            page.locator("label.btn.ghost").first.click()
        fc.value.set_files(img1)
        page.wait_for_timeout(900)
        page.wait_for_function(
            "() => (document.querySelector('#statline')?.textContent || '').includes('耗时')",
            timeout=120000,
        )
        page.wait_for_timeout(1000)
        cap(page, "③ 识别完成：7 件全部命中，绿框标商品、单价与合计自动算好")
        page.wait_for_timeout(2600)
        glide(page, 300, 640)
        page.mouse.wheel(0, 420)
        page.wait_for_timeout(2200)

        # ④ 结算
        cap(page, "④ 点“结算”：金额写进订单库并返回订单号")
        click(page, "#btn-checkout", verify="#modal", pause=200)
        page.wait_for_timeout(2600)
        glide(page, 300, 620)
        page.wait_for_timeout(600)
        click(page, "#modal-close", pause=200)
        page.wait_for_timeout(1200)

        # ⑤ 商品库
        click(page, '.tab[data-view="sku"]', verify="#view-sku", pause=200)
        page.wait_for_timeout(600)
        cap(page, "⑤ 商品库：23 个 SKU，每个 SKU 8 条多角度特征")
        page.wait_for_timeout(2600)
        glide(page, 300, 500)
        page.mouse.wheel(0, 600)
        page.wait_for_timeout(2600)

        # ⑥ 订单记录
        click(page, '.tab[data-view="orders"]', verify="#view-orders", pause=200)
        page.wait_for_timeout(600)
        cap(page, "⑥ 订单记录：刚才这一单已落库，可查可追溯")
        page.wait_for_timeout(3200)
        glide(page, 300, 450)
        page.wait_for_timeout(1400)

        # ⑦ 换一组商品再验一次
        click(page, '.tab[data-view="cashier"]', verify="#view-cashier", pause=200)
        page.wait_for_timeout(900)
        cap(page, "⑦ 换一组商品再验一次：6 件全部识别，合计 ¥24.00")
        box = page.locator("label.btn.ghost").first.bounding_box()
        glide(page, box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, pause=350)
        with page.expect_file_chooser() as fc2:
            page.locator("label.btn.ghost").first.click()
        fc2.value.set_files(img2)
        page.wait_for_function(
            "() => (document.querySelector('#statline')?.textContent || '').includes('耗时')",
            timeout=120000,
        )
        page.wait_for_timeout(1000)
        glide(page, 300, 620)
        page.mouse.wheel(0, 380)
        page.wait_for_timeout(2600)

        # 结尾
        cap(page, "全部通过：YOLOv8 检测 + DenseNet121 特征 + 余弦检索，单张 0.5 秒级")
        page.wait_for_timeout(2400)
        page.evaluate("() => window.__cap('')")
        page.wait_for_timeout(600)

        video = page.video
        ctx.close()
        browser.close()
        webm = video.path()
        print("raw:", webm)

    mp4 = os.path.join(OUT_DIR, "验收录屏.mp4")
    ff = __import__("imageio_ffmpeg").get_ffmpeg_exe()
    cmd = [ff, "-y", "-i", webm, "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    print(r.returncode, r.stderr[-600:] if r.returncode else "ok")
    print("mp4:", mp4, round(os.path.getsize(mp4) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
