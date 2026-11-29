# -*- coding: utf-8 -*-
"""录制「实时摄像头识别」演示：Playwright 操作运行中的服务，真实录屏。

本机没有可用商品实物，这里用一块 canvas 模拟 USB 摄像头画面（MediaStream），
画面里商品是真实商品抠图，识别与计价全部走真实的 /api/detect → GPU 推理。

产物：docs/demo/实时识别录屏.mp4
"""
import base64
import os
import shutil
import subprocess

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "docs", "demo")
ASSET = os.path.join(OUT_DIR, "live_assets")
RAW_DIR = os.path.join(OUT_DIR, "_raw_live")
BASE = "http://127.0.0.1:8000"
W, H = 600, 1000

CAPTION_CSS = r"""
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
"""

OVERLAY = r"""
(() => {
  const st = document.createElement('style'); st.textContent = `%s`; document.head.appendChild(st);
  const cap = document.createElement('div'); cap.id = '__cap'; document.body.appendChild(cap);
  const cur = document.createElement('div'); cur.id = '__cur'; document.body.appendChild(cur);
  window.__cap = (t) => { cap.textContent = t || ''; cap.style.opacity = t ? '1' : '0'; };
  document.addEventListener('mousemove', (e) => {
    cur.style.left = e.clientX + 'px'; cur.style.top = e.clientY + 'px';
  });
})()
""" % CAPTION_CSS


def data_url(path):
    ext = "jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "png"
    with open(path, "rb") as f:
        return "data:image/%s;base64,%s" % (ext, base64.b64encode(f.read()).decode())


CAMERA = r"""
(() => {
  const A = __ASSETS__;
  const CW = 1280, CH = 720;
  const cv = document.createElement('canvas');
  cv.width = CW; cv.height = CH;
  const ctx = cv.getContext('2d');

  const bg = new Image();
  let bgReady = false;
  bg.onload = () => { bgReady = true; };
  bg.src = A.bg;

  const items = A.items.map((it) => {
    const im = new Image();
    im.src = it.src;
    return { im, h: it.h };
  });

  let placed = [];            // [{i, t0}]
  let last = 0;

  function slots(n) {
    if (n <= 1) return [0.50];
    if (n === 2) return [0.28, 0.72];
    if (n === 3) return [0.24, 0.50, 0.76];
    return Array.from({ length: n }, (_, k) => 0.12 + 0.76 * k / (n - 1));
  }

  function draw() {
    const now = performance.now();
    const dt = Math.min(0.08, (now - last) / 1000 || 0.016);
    last = now;

    ctx.fillStyle = '#20241f';
    ctx.fillRect(0, 0, CW, CH);
    if (bgReady) ctx.drawImage(bg, 0, 0, CW, CH);

    const n = placed.length;
    if (!n) return;
    const xs = slots(n);
    const base = CH * 0.90;

    // 按进入顺序绘制，后放的压在前面
    placed.forEach((p, k) => {
      const it = items[p.i];
      if (!it || !it.im.complete) return;
      const prog = Math.min(1, (now - p.t0) / 600);
      const ease = 1 - Math.pow(1 - prog, 3);
      const w = it.im.width * (it.h / it.im.height);
      const fx = CW * (0.24 + 0.26 * Math.min(k, 2));   // 固定三个槽位，避免后来的商品把前面的“挤走”
      const cx = fx + (1 - ease) * 260;
      const bob = Math.sin(now / 900 + k * 1.7) * 2.2;

      // 影子
      ctx.save();
      ctx.globalAlpha = 0.22 * ease;
      ctx.fillStyle = '#3b2f24';
      ctx.beginPath();
      ctx.ellipse(cx, base + 4, w * 0.52, 14, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      ctx.save();
      ctx.globalAlpha = ease;
      ctx.translate(cx, base - it.h / 2 + bob);
      ctx.rotate((-2 + k) * Math.PI / 180);
      ctx.drawImage(it.im, -w / 2, -it.h / 2, w, it.h);
      ctx.restore();
    });
  }

  setInterval(draw, 66);

  const stream = cv.captureStream(15);
  window.__cam = {
    show(list) { placed = list.map((i) => ({ i, t0: performance.now() })); },
    stream,
    state: () => ({ n: placed.length }),
  };

  // 把 getUserMedia 指到这块 canvas，浏览器侧拿到的就是一条真实的 MediaStream
  if (navigator.mediaDevices) {
    navigator.mediaDevices.getUserMedia = async () => stream;
  }
})()
"""


def build_assets():
    items = []
    for sku in ("SKU008", "SKU001", "SKU004"):
        p = os.path.join(ASSET, sku + ".png")
        from PIL import Image
        im = Image.open(p)
        items.append({"src": data_url(p), "h": min(340, im.size[1])})
    return {"bg": data_url(os.path.join(ASSET, "bg.jpg")), "items": items}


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

    cam_script = CAMERA.replace("__ASSETS__", __import__("json").dumps(build_assets()))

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
        page.add_init_script(cam_script)
        page.goto(BASE, wait_until="load")

        # 等 GPU 就绪 + 摄像头起流
        page.wait_for_function(
            "() => (document.querySelector('#status-text')?.textContent || '').includes('GPU')",
            timeout=60000,
        )
        page.wait_for_function(
            "() => { const v = document.querySelector('#live-video');"
            " const c = document.querySelector('#live-cover');"
            " return v && v.videoWidth > 0 && c && c.classList.contains('hidden'); }",
            timeout=30000,
        )
        print("stage: camera ready")
        page.evaluate(OVERLAY)
        page.evaluate("() => window.__cam.show([])")
        cap(page, "① 打开收银台：摄像头自动启动，画面实时送进 GPU 推理")
        page.wait_for_timeout(2400)

        cap(page, "② 把第一件商品放到镜头前，画面里自动出现识别框")
        print("stage: show1")
        page.evaluate("() => window.__cam.show([0])")
        page.wait_for_function("() => window.__sm.state.cart.length >= 1", timeout=40000)
        print("stage: cart1", page.evaluate("() => window.__sm.state.cart.length"))
        page.wait_for_timeout(1200)
        cap(page, "③ 识别即入单：名称、单价、数量自动写在“本单商品”里")
        page.wait_for_timeout(1800)

        cap(page, "④ 继续放第二件，无需任何点击，自动累加")
        page.evaluate("() => window.__cam.show([0,1])")
        print("stage: show2")
        page.wait_for_function("() => window.__sm.state.cart.length >= 2", timeout=40000)
        print("stage: cart2", page.evaluate("() => window.__sm.state.cart.length"))
        page.wait_for_timeout(1800)

        page.evaluate("() => window.__cam.show([0,1,2])")
        print("stage: show3")
        page.wait_for_function("() => window.__sm.state.cart.length >= 3", timeout=40000)
        print("stage: cart3", page.evaluate("() => window.__sm.state.cart.length"))
        page.wait_for_timeout(900)
        cap(page, "⑤ 第三件也进来了：三件全部命中，合计自动汇总")
        page.wait_for_timeout(1600)
        glide(page, 300, 640)
        page.mouse.wheel(0, 420)
        page.wait_for_timeout(1800)

        cap(page, "⑥ 点“结算”：金额写入订单库并返回订单号")
        click(page, "#btn-checkout", verify="#modal", pause=200)
        page.wait_for_timeout(2400)
        glide(page, 300, 620)
        page.wait_for_timeout(400)
        click(page, "#modal-close", pause=200)
        page.wait_for_timeout(1200)

        click(page, '.tab[data-view="orders"]', verify="#view-orders", pause=200)
        page.wait_for_timeout(600)
        cap(page, "⑦ 订单记录：刚才这一单已落库，可查可追溯")
        page.wait_for_timeout(2600)
        glide(page, 300, 450)

        cap(page, "")
        page.wait_for_timeout(400)

        video = page.video
        ctx.close()
        browser.close()
        webm = video.path()
        print("raw:", webm)

    mp4 = os.path.join(OUT_DIR, "实时识别录屏.mp4")
    ff = __import__("imageio_ffmpeg").get_ffmpeg_exe()
    cmd = [ff, "-y", "-i", webm, "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    print(r.returncode, r.stderr[-600:] if r.returncode else "ok")
    print("mp4:", mp4, round(os.path.getsize(mp4) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
