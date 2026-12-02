/* 智慧商超 · AI 收银台 前端逻辑 */
(function () {
  "use strict";

  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));

  const state = {
    view: "cashier",
    cart: [],            // {sku_id,name,price,qty,thumb}
    gallery: [],         // 注册用图片 File
    health: null,
    busy: false,
  };

  /* ---------------- 基础工具 ---------------- */
  function toast(msg, ms) {
    const t = $("#toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(t._timer);
    t._timer = setTimeout(() => t.classList.remove("show"), ms || 2200);
  }

  function api(path, opts) {
    return fetch(path, opts).then(async (r) => {
      const data = await r.json().catch(() => ({ ok: false, msg: "服务无响应" }));
      if (!r.ok || data.ok === false) throw new Error(data.msg || ("HTTP " + r.status));
      return data;
    });
  }

  function money(v) { return "¥" + Number(v || 0).toFixed(2); }

  /* ---------------- 视图切换 ---------------- */
  function switchView(name) {
    state.view = name;
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + name));
    $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
    window.scrollTo({ top: 0, behavior: "smooth" });
    if (name === "sku") loadSku();
    if (name === "orders") loadOrders();
    if (name === "cashier" && !live.running) startLive();
    syncCheckoutBar();
  }

  $$(".tab").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));

  /* ---------------- 健康检查 ---------------- */
  async function loadHealth() {
    try {
      const h = await api("/api/health");
      state.health = h;
      $("#dot").className = "dot ok";
      $("#status-text").textContent =
        (h.device.indexOf("GPU") === 0 ? "GPU 就绪" : "CPU 模式") + " · " + h.sku_count + " 个商品";
      $("#seed-box").classList.toggle("hidden", h.feature_count > 0);
      $("#statline").textContent =
        h.arch + " · 特征 " + h.feature_count + " 条 · 维度 " + h.dim + " · 阈值 " + h.threshold +
        (h.ssl_url ? " · 手机摄像头 " + h.ssl_url : (h.http_url ? " · 手机访问 " + h.http_url : ""));

      const phoneCard = $("#phone-card");
      if (h.ssl_url) {
        if (!phoneCard.dataset.url || phoneCard.dataset.url !== h.ssl_url) {
          phoneCard.dataset.url = h.ssl_url;
          $("#phone-url").textContent = h.ssl_url;
          $("#phone-url").href = h.ssl_url;
          $("#phone-qr").src = "/api/qr?text=" + encodeURIComponent(h.ssl_url);
        }
        phoneCard.classList.remove("hidden");
      } else {
        phoneCard.classList.add("hidden");
      }
    } catch (e) {
      $("#dot").className = "dot bad";
      $("#status-text").textContent = "服务未连接";
    }
  }

  /* ================= 实时摄像头识别 ================= */
  const live = {
    stream: null,
    running: false,
    busy: false,
    tracks: [],       // {bbox, hits, last, item, added}
    recentAdded: [],  // {bbox, sku, t} 最近入单的框，防止同一件商品被分块重复计数
    frames: 0,
    t0: 0,
    fpsTimer: 0,
    cooldown: 0,
    lastText: "",
    emptyRun: 0,
  };
  const capCanvas = document.createElement("canvas");

  async function startLive() {
    const cover = $("#live-cover"), txt = $("#live-cover-txt");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      txt.innerHTML = "当前环境不支持摄像头调用<br><span style='opacity:.7'>需要 localhost 或 HTTPS 访问</span>";
      return;
    }
    cover.classList.remove("hidden");
    txt.textContent = "正在启动摄像头…";
    try {
      live.stream = await navigator.mediaDevices.getUserMedia({
        // 取高一点：检测器会把整帧缩到 640，但商品裁剪块要从这一帧上取，
        // 帧越小裁出来的商品越糊，特征就和库里的白底图对不上。
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1920 }, height: { ideal: 1080 },
          // 手机端尽量别用数码变焦/超广角，边缘畸变会让包装变形
          zoom: { ideal: 1 },
        },
        audio: false,
      });
      const v = $("#live-video");
      v.srcObject = live.stream;
      await v.play().catch(() => {});
      cover.classList.add("hidden");
      $("#live-badge").classList.add("show");
      live.running = true;
      live.t0 = performance.now();
      loopDetect();
    } catch (e) {
      const why = e && e.name === "NotAllowedError"
        ? "浏览器拒绝了摄像头权限：点地址栏的相机图标允许后刷新页面"
        : (e && e.name === "NotFoundError" ? "没有找到可用摄像头，可用下方拍照/选图" : (e && e.message) || "未知错误");
      txt.innerHTML = "没能打开摄像头<br><span style='opacity:.7'>" + why + "</span>";
      $("#live-badge").classList.remove("show");
    }
  }

  function loopDetect() {
    if (!live.running) return;
    if (state.view !== "cashier" || document.hidden) { setTimeout(loopDetect, 300); return; }
    const v = $("#live-video");
    if (v.readyState < 2 || !v.videoWidth) { setTimeout(loopDetect, 200); return; }
    if (live.busy) { setTimeout(loopDetect, 100); return; }

    live.busy = true;
    const w = v.videoWidth, h = v.videoHeight;
    const scale = Math.min(1, 1280 / Math.max(w, h));   // 与服务端 1280 上限对齐，不重复缩
    capCanvas.width = Math.round(w * scale);
    capCanvas.height = Math.round(h * scale);
    capCanvas.getContext("2d").drawImage(v, 0, 0, capCanvas.width, capCanvas.height);

    capCanvas.toBlob(async (blob) => {
      if (!blob) { live.busy = false; setTimeout(loopDetect, 120); return; }
      const fd = new FormData();
      fd.append("image", blob, "frame.jpg");
      const t0 = performance.now();
      try {
        const res = await api("/api/detect", { method: "POST", body: fd });
        onFrame(res, (performance.now() - t0) / 1000);
      } catch (e) {
        $("#live-fps").textContent = "识别失败：" + e.message;
      } finally {
        live.busy = false;
        setTimeout(loopDetect, 40);
      }
    }, "image/jpeg", 0.85);
  }

  const TRACK_IOU = 0.3;
  const TRACK_TTL = 2600;    // 目标消失多久后移除（手抖漏一帧不该把轨迹丢掉重来）
  const TRACK_HITS = 3;      // 连续命中多少帧才入单，抗抖动

  function iou(a, b) {
    const x0 = Math.max(a[0], b[0]), y0 = Math.max(a[1], b[1]);
    const x1 = Math.min(a[2], b[2]), y1 = Math.min(a[3], b[3]);
    const iw = x1 - x0, ih = y1 - y0;
    if (iw <= 0 || ih <= 0) return 0;
    const inter = iw * ih;
    const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return inter / (ua || 1);
  }

  // 同一目标的判定：重叠够高，或中心离得近（商品被拿起/放下时位置会连续移动）
  function sameTarget(a, b) {
    if (iou(a, b) > 0.3) return true;
    const ca = [(a[0] + a[2]) / 2, (a[1] + a[3]) / 2];
    const cb = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
    const d = Math.hypot(ca[0] - cb[0], ca[1] - cb[1]);
    const s = Math.max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]);
    return d < 0.32 * s;
  }

  // 同一件商品被检测器切成上下/左右两块：两块拼在一起就算一件
  function splitOfSame(a, b) {
    const [ax0, ay0, ax1, ay1] = a, [bx0, by0, bx1, by1] = b;
    const w = Math.min(ax1 - ax0, bx1 - bx0);
    const h = Math.min(ay1 - ay0, by1 - by0);
    const ox = Math.min(ax1, bx1) - Math.max(ax0, bx0);
    const oy = Math.min(ay1, by1) - Math.max(ay0, by0);
    if (ox > 0 && oy > 0) return ox > 0.5 * w || oy > 0.5 * h;
    // 分离的情况：必须一条边基本重合、另一条边贴近（缝隙小于短边的 18%）
    if (ox > 0.6 * w && oy < 0 && -oy < 0.18 * h) return true;
    if (oy > 0.6 * h && ox < 0 && -ox < 0.18 * w) return true;
    return false;
  }

  const DEDUP_FRAGMENT = !new URLSearchParams(location.search).has("nodup");  // ?nodup=1 可关闭碎片合并（调试用）

  function onFrame(res, rtt) {
    live.frames++;
    const qtyNow = state.cart.reduce((s, c) => s + c.qty, 0);
    // 连续几帧一个东西都没框出来时，直接告诉人怎么摆，比只显示“已入单 0 件”有用
    live.emptyRun = (res.items || []).length ? 0 : (live.emptyRun || 0) + 1;
    live.lastText = live.emptyRun >= 4
      ? "没框到商品：拿近一点、包装正面朝上、避开逆光和反光"
      : "识别 " + res.elapsed + "s/帧 · 已入单 " + qtyNow + " 件";
    refreshLiveFps();
    const now = performance.now();
    const used = new Set();

    // 实时只认“自己够有把握”的：服务端会用决胜头（head/arbiter）在低分处补判，
    // 单张拍照时那是好事，但实时画面糊、货在暗处时容易补成别的 SKU，
    // 所以实时要求 kNN 原始分达到阈值，否则只画框提示“把握不足”，不进待确认。
    const liveThr = (state.health && state.health.threshold) || 0.62;
    const isSure = (x) => x && x.status === "matched" && (x.score || 0) >= liveThr;

    (res.items || []).forEach((it) => {
      let best = null, bestV = false;
      live.tracks.forEach((t) => {
        if (used.has(t)) return;
        if (sameTarget(t.bbox, it.bbox)) { bestV = true; best = t; }
      });
      if (best) {
        best.bbox = it.bbox; best.hits += 1; best.last = now;
        // 一帧清楚一帧糊：别让最后一帧覆盖前面的好结果，轨迹里留分数最高的那帧作证据
        const prev = best.item;
        if (!prev || (it.score || 0) > (prev.score || 0) ||
            (it.status === "matched" && prev.status !== "matched")) {
          best.item = it;
        }
        used.add(best);
      } else {
        const t = { bbox: it.bbox, item: it, hits: 1, last: now, added: false };
        live.tracks.push(t);
        used.add(t);
      }
    });

    live.tracks = live.tracks.filter((t) => now - t.last < TRACK_TTL);

    // 同一件商品偶尔会被检出两个高度重叠的框：只保留命中次数更多的那个
    const keep = [];
    live.tracks.slice().sort((a, b) => b.hits - a.hits).forEach((t) => {
      if (!keep.some((k) => iou(k.bbox, t.bbox) > 0.55)) keep.push(t);
    });
    live.tracks = keep;

    let added = 0;
    live.recentAdded = live.recentAdded.filter((b) => now - b.t < 9000);
    live.tracks.forEach((t) => {
      if (now < live.cooldown) { t.added = true; return; }   // 结算后冷却，台面没拿走的商品不重复入单
      if (!t.added && t.hits >= TRACK_HITS && isSure(t.item)) {
        // 只有“明显是同一件被切块/重复框”才并成一件：
        // 框高度重叠（IoU>0.3），或同 SKU 且两块拼在一起。
        // 原来“整幅只有一个 SKU 就只算一件”会把两瓶一样的饮料并掉，店里买两瓶是常事，去掉。
        const dup = DEDUP_FRAGMENT && live.recentAdded.some((b) =>
          iou(b.bbox, t.bbox) > 0.30 ||
          (b.sku === t.item.sku_id && splitOfSame(b.bbox, t.bbox)));
        if (dup) {
          t.added = true;
          return;
        }
        t.added = true;
        queuePending(t.item);
        live.recentAdded.push({ bbox: t.bbox, sku: t.item.sku_id, t: now });
        added++;
      }
    });
    if (added) {
      const stage = $("#live-stage");
      stage.classList.add("flash");
      setTimeout(() => stage.classList.remove("flash"), 320);
    }
    drawOverlay(res);
  }

  function drawOverlay(res) {
    const cv = $("#live-overlay");
    if (cv.width !== res.w || cv.height !== res.h) { cv.width = res.w; cv.height = res.h; }
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    const s = cv.width / 1280;                // 线宽/字号随分辨率缩放
    const fs = Math.max(16, Math.round(24 * s));
    const bh = fs + 9 * s;
    const placed = [];                        // 已经画过的标签矩形，避免并排时互相压字

    live.tracks.filter((t) => t.hits >= 2).forEach((t) => {
      const [x0, y0, x1, y1] = t.bbox;
      const thr = (state.health && state.health.threshold) || 0.62;
      // 已经进待确认的件，说明它曾在更清楚的一帧达到过阈值，不要因为当前这帧糊了就标“把握不足”
      const weak = !t.added && t.item.status === "matched" && (t.item.score || 0) < thr;
      const ok = t.added || (t.item.status === "matched" && !weak);
      const color = weak ? "#f2994a" : (ok ? (t.added ? "#f5b942" : "#8fe3b6") : "#ff6b6b");
      ctx.lineWidth = Math.max(2, 4 * s);
      ctx.strokeStyle = color;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

      const short = t.item.name && t.item.name.length > 10 ? t.item.name.slice(0, 10) + "…" : (t.item.name || "商品");
      const label = weak ? "把握不足" : (ok ? (short + (t.added ? " 待确认" : " …")) : "未注册");
      ctx.font = "600 " + fs + "px 'Microsoft YaHei', sans-serif";
      const tw = ctx.measureText(label).width;
      const bw = tw + 14 * s;
      // 标签优先画在框下方；与已画的标签重叠就整体下移，贴底了再翻到框上方
      let by = y1 + 5 * s;
      if (by + bh > cv.height) by = Math.max(0, y0 - bh - 5 * s);
      let bx = Math.max(2, Math.min(cv.width - bw - 2, (x0 + x1) / 2 - bw / 2));
      for (let k = 0; k < 6; k++) {
        const hit = placed.some((r) => bx < r[2] && bx + bw > r[0] && by < r[3] && by + bh > r[1]);
        if (!hit) break;
        by += bh + 3 * s;
        if (by + bh > cv.height) { by = Math.max(0, y0 - (k + 1) * (bh + 3 * s) - 5 * s); }
      }
      placed.push([bx, by, bx + bw, by + bh]);
      ctx.fillStyle = ok ? (t.added ? "rgba(200,140,20,.92)" : "rgba(22,120,86,.72)") : "rgba(200,60,60,.9)";
      ctx.fillRect(bx, by, bw, bh);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, bx + 7 * s, by + fs + 1 * s);
    });
  }

  /* ================= 本单购物车 ================= */
  function addSku(it) {
    const ex = state.cart.find((c) => c.sku_id === it.sku_id);
    if (ex) ex.qty += 1;
    else state.cart.push({ sku_id: it.sku_id, name: it.name, price: it.price, qty: 1, thumb: it.cover || it.crop });
    renderCart();
  }

  /* ================= 待确认（识别到 ≠ 记账，人点确认才计入） ================= */
  const pending = [];

  function queuePending(it) {
    const ex = pending.find((p) => p.sku_id === it.sku_id);
    if (ex) {
      ex.qty += 1;
      ex.score = Math.max(ex.score || 0, it.score || 0);
    } else {
      pending.push({
        sku_id: it.sku_id, name: it.name, price: it.price, qty: 1,
        thumb: it.cover || it.crop, score: it.score || 0,
      });
    }
    renderPending();
  }

  function pendingQty() { return pending.reduce((s, p) => s + p.qty, 0); }

  function renderPending() {
    const card = $("#pending-card"), ul = $("#pending-list");
    if (!card) return;
    const qty = pendingQty();
    card.classList.toggle("hidden", qty === 0);
    $("#pending-sum").textContent = qty
      ? qty + " 件 · " + money(pending.reduce((s, p) => s + p.price * p.qty, 0))
      : "";
    ul.innerHTML = "";
    pending.forEach((p) => {
      const li = document.createElement("li");
      li.className = "item";
      li.innerHTML = '<img class="thumb" alt="">' +
        '<div class="meta"><div class="name"></div><div class="sub"></div></div>' +
        '<div class="tail"></div>';
      if (p.thumb) $(".thumb", li).src = p.thumb;
      $(".name", li).textContent = p.name;
      $(".sub", li).textContent = p.sku_id + " · " + money(p.price) +
        (p.score ? " · 分 " + Number(p.score).toFixed(2) : "");

      const tail = $(".tail", li);
      const pr = document.createElement("div");
      pr.className = "price";
      pr.textContent = money(p.price * p.qty);
      tail.appendChild(pr);

      const row = document.createElement("div");
      row.className = "stepper";
      const ok = document.createElement("button");
      ok.textContent = "确认" + (p.qty > 1 ? "×" + p.qty : "");
      ok.addEventListener("click", () => commitPending([p]));
      const no = document.createElement("button");
      no.textContent = "×";
      no.addEventListener("click", () => dropPending(p));
      row.appendChild(ok);
      row.appendChild(no);
      tail.appendChild(row);
      ul.appendChild(li);
    });
    refreshLiveFps();
  }

  function commitPending(list) {
    if (!list.length) return;
    list.forEach((p) => {
      const ex = state.cart.find((c) => c.sku_id === p.sku_id);
      if (ex) ex.qty += p.qty;
      else state.cart.push({ sku_id: p.sku_id, name: p.name, price: p.price, qty: p.qty, thumb: p.thumb });
    });
    list.forEach((p) => {
      const i = pending.indexOf(p);
      if (i >= 0) pending.splice(i, 1);
    });
    renderCart();
    renderPending();
    toast("已计入 " + list.reduce((s, p) => s + p.qty, 0) + " 件");
  }

  function dropPending(p) {
    const i = pending.indexOf(p);
    if (i >= 0) pending.splice(i, 1);
    renderPending();
  }

  function clearPending(silent) {
    pending.length = 0;
    renderPending();
    if (!silent) toast("已清空待确认，不计账");
  }

  function refreshLiveFps() {
    const el = $("#live-fps");
    if (!el || !live.lastText) return;
    el.textContent = live.lastText + " · 待确认 " + pendingQty() + " 件";
  }

  function renderCart() {
    const ul = $("#item-list");
    const items = state.cart;
    const qty = items.reduce((s, c) => s + c.qty, 0);
    $("#result-sum").textContent = qty ? (qty + " 件 · " + items.length + " 种") : "";
    $("#result-sum").classList.toggle("hidden", !qty);
    $("#result-empty").classList.toggle("hidden", items.length > 0);

    ul.innerHTML = "";
    items.forEach((c) => {
      const li = document.createElement("li");
      li.className = "item";
      li.innerHTML =
        '<img class="thumb" alt="">' +
        '<div class="meta"><div class="name"></div><div class="sub"></div></div>' +
        '<div class="tail"></div>';
      const img = $(".thumb", li);
      if (c.thumb) img.src = c.thumb;
      $(".name", li).textContent = c.name;
      $(".sub", li).textContent = c.sku_id + " · " + money(c.price);

      const tail = $(".tail", li);
      const pr = document.createElement("div");
      pr.className = "price";
      pr.textContent = money(c.price * c.qty);
      const box = document.createElement("div");
      box.className = "stepper";
      box.innerHTML = '<button data-d="-1">−</button><span>' + c.qty + '</span><button data-d="1">+</button>';
      box.querySelectorAll("button").forEach((b) =>
        b.addEventListener("click", () => bump(c.sku_id, Number(b.dataset.d))));
      tail.appendChild(pr);
      tail.appendChild(box);
      ul.appendChild(li);
    });

    const total = items.reduce((s, c) => s + c.price * c.qty, 0);
    $("#total").textContent = money(total);
    $("#btn-checkout").disabled = items.length === 0;
    syncCheckoutBar();
  }

  function bump(sku, delta) {
    const c = state.cart.find((x) => x.sku_id === sku);
    if (!c) return;
    c.qty += delta;
    if (c.qty <= 0) state.cart = state.cart.filter((x) => x !== c);
    renderCart();
  }

  function clearCart(silent) {
    state.cart = [];
    live.tracks = [];
    live.recentAdded = [];
    renderCart();
    if (!silent) toast("已清空本单");
  }

  $("#btn-clear-cart").addEventListener("click", () => clearCart(false));
  $("#btn-pending-confirm").addEventListener("click", () => commitPending(pending.slice()));
  $("#btn-pending-drop").addEventListener("click", () => clearPending(false));

  function syncCheckoutBar() {
    const show = state.view === "cashier" && state.cart.length > 0;
    $("#checkout-bar").classList.toggle("show", show);
  }

  /* ---------------- 备用：拍照 / 选图 ---------------- */
  const fileCamera = $("#file-camera");
  const fileAlbum = $("#file-album");

  function onFile(input) {
    input.addEventListener("change", () => {
      const f = input.files && input.files[0];
      input.value = "";
      if (f) recognize(f);
    });
  }
  onFile(fileCamera);
  onFile(fileAlbum);

  const dz = $("#dropzone");
  ["dragenter", "dragover"].forEach((ev) =>
    dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) =>
    dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("over"); }));
  dz.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) recognize(f);
  });
  window.addEventListener("paste", (e) => {
    const it = e.clipboardData && e.clipboardData.items;
    if (!it) return;
    for (const i of it) {
      if (i.type && i.type.indexOf("image") === 0) { recognize(i.getAsFile()); break; }
    }
  });

  async function recognize(file) {
    if (state.busy) return;
    state.busy = true;
    const url = URL.createObjectURL(file);
    $("#shot").src = url;
    $("#preview").classList.remove("hidden");
    $("#scan").classList.remove("hide");
    $("#statline").textContent = "识别中…";

    const fd = new FormData();
    fd.append("image", file);
    try {
      const res = await api("/api/recognize", { method: "POST", body: fd });
      $("#shot").src = res.image;
      $("#scan").classList.add("hide");
      (res.items || []).filter((i) => i.status === "matched").forEach((it) => queuePending(it));
      $("#statline").textContent =
        "识别 " + res.count + " 件 · 命中 " + res.matched + " · 未知 " + res.unknown +
        " · 耗时 " + res.elapsed + "s";
      const unknown = (res.items || []).filter((i) => i.status !== "matched");
      if (res.count === 0) toast("没有检测到商品，试试白底/纯净背景再拍");
      else if (unknown.length) toast("有 " + unknown.length + " 件未注册，可去「注册」页补录");
    } catch (e) {
      $("#scan").classList.add("hide");
      $("#statline").textContent = "识别失败：" + e.message;
      toast("识别失败：" + e.message, 3000);
    } finally {
      state.busy = false;
      URL.revokeObjectURL(url);
    }
  }

  $("#btn-close-preview").addEventListener("click", () => $("#preview").classList.add("hidden"));

  /* ---------------- 结算 ---------------- */
  $("#btn-checkout").addEventListener("click", async () => {
    if (!state.cart.length) return;
    $("#btn-checkout").disabled = true;
    try {
      const res = await api("/api/checkout", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items: state.cart.map((c) => ({ sku_id: c.sku_id, name: c.name, price: c.price, qty: c.qty })) }),
      });
      $("#modal-title").textContent = "结算成功";
      $("#modal-sub").textContent = "订单 " + res.order_id + " · 应收 " + money(res.total) + " · 共 " +
        res.items.reduce((s, i) => s + i.qty, 0) + " 件";
      $("#modal").classList.remove("hidden");
      state.cart = [];
      live.tracks = [];
      live.recentAdded = [];
      live.cooldown = performance.now() + 5000;
      clearPending(true);
      renderCart();
      $("#preview").classList.add("hidden");
    } catch (e) {
      toast("结算失败：" + e.message, 3000);
    } finally {
      $("#btn-checkout").disabled = state.cart.length === 0;
    }
  });

  $("#modal-close").addEventListener("click", () => $("#modal").classList.add("hidden"));

  /* ---------------- 一键载入演示库 ---------------- */
  $("#btn-seed").addEventListener("click", async () => {
    const btn = $("#btn-seed");
    btn.disabled = true;
    btn.textContent = "载入中…";
    try {
      const res = await api("/api/seed", { method: "POST" });
      toast("已载入 " + res.skus + " 个商品，特征 " + res.features + " 条");
      await loadHealth();
      loadSku();
    } catch (e) {
      toast("载入失败：" + e.message, 3000);
    } finally {
      btn.disabled = false;
      btn.textContent = "一键载入 8 个演示商品";
    }
  });

  /* ---------------- 注册 ---------------- */
  const regInputs = [$("#reg-camera"), $("#reg-album")];
  regInputs.forEach((inp) =>
    inp.addEventListener("change", () => {
      Array.from(inp.files || []).forEach((f) => state.gallery.push(f));
      inp.value = "";
      renderGallery();
    }));

  function renderGallery() {
    const g = $("#gallery");
    g.innerHTML = "";
    state.gallery.forEach((f, i) => {
      const div = document.createElement("div");
      div.className = "g-item";
      const img = document.createElement("img");
      img.src = URL.createObjectURL(f);
      const x = document.createElement("button");
      x.className = "x";
      x.textContent = "×";
      x.addEventListener("click", () => { state.gallery.splice(i, 1); renderGallery(); });
      div.appendChild(img);
      div.appendChild(x);
      g.appendChild(div);
    });
    $("#gallery-tip").textContent = "已选 " + state.gallery.length + " 张" +
      (state.gallery.length && state.gallery.length < 3 ? "（建议 5 张以上，多角度）" : "");
    $("#btn-register").disabled = state.gallery.length === 0 || !$("#reg-name").value.trim();
  }

  $("#btn-clear-gallery").addEventListener("click", () => { state.gallery = []; renderGallery(); });
  $("#reg-name").addEventListener("input", renderGallery);

  $("#btn-register").addEventListener("click", async () => {
    const name = $("#reg-name").value.trim();
    const price = $("#reg-price").value;
    const pack = $("#reg-pack").value;
    if (!name) return toast("请填写商品名称");
    if (!state.gallery.length) return toast("至少拍一张商品图");
    const btn = $("#btn-register");
    btn.disabled = true;
    btn.textContent = "注册中…";
    const fd = new FormData();
    fd.append("name", name);
    fd.append("price", price || "0");
    fd.append("pack", pack);
    fd.append("sku_id", "");
    state.gallery.forEach((f) => fd.append("files", f, f.name || "x.jpg"));
    try {
      const res = await api("/api/register", { method: "POST", body: fd });
      toast("注册成功：" + name + "（新入库 " + res.added + " 条特征）");
      state.gallery = [];
      renderGallery();
      $("#reg-name").value = "";
      $("#reg-price").value = "";
      await loadHealth();
      loadSku();
      switchView("sku");
    } catch (e) {
      toast("注册失败：" + e.message, 3200);
    } finally {
      btn.disabled = false;
      btn.textContent = "提交注册";
    }
  });

  /* ---------------- 商品库 ---------------- */
  async function loadSku() {
    try {
      const res = await api("/api/sku");
      const ul = $("#sku-list");
      ul.innerHTML = "";
      $("#sku-count").textContent = res.items.length + " 个";
      if (!res.items.length) {
        ul.innerHTML = '<li class="hint">还没有商品，去「注册」页添加，或一键载入演示商品。</li>';
        return;
      }
      res.items.forEach((s) => {
        const li = document.createElement("li");
        li.className = "sku-row";
        li.innerHTML =
          '<img class="thumb" alt="">' +
          '<div class="meta"><div class="name"></div><div class="sub"></div></div>' +
          '<button class="mini danger">删除</button>';
        const img = $(".thumb", li);
        img.style.width = "46px"; img.style.height = "46px";
        img.style.borderRadius = "10px"; img.style.objectFit = "cover";
        if (s.cover) img.src = s.cover;
        $(".name", li).textContent = s.name;
        $(".sub", li).textContent = s.sku_id + " · " + (s.pack || "-") + " · 特征 " + s.n_feat + " 条";
        $(".mini", li).addEventListener("click", async () => {
          if (!confirm("确定删除「" + s.name + "」及其全部特征？")) return;
          try { await api("/api/sku/" + s.sku_id, { method: "DELETE" }); loadSku(); loadHealth(); }
          catch (e) { toast("删除失败：" + e.message); }
        });
        ul.appendChild(li);
      });
    } catch (e) { /* 未连接时忽略 */ }
  }

  /* ---------------- 订单 ---------------- */
  async function loadOrders() {
    try {
      const res = await api("/api/orders");
      const ul = $("#order-list");
      ul.innerHTML = "";
      $("#order-count").textContent = res.items.length + " 单";
      if (!res.items.length) {
        ul.innerHTML = '<li class="hint">暂无订单。</li>';
        return;
      }
      res.items.forEach((o) => {
        const li = document.createElement("li");
        li.className = "order-row";
        const when = new Date(o.created_at * 1000).toLocaleString("zh-CN", { hour12: false });
        const lines = o.payload.items.map((i) => i.name + " ×" + i.qty + "　" + money(i.subtotal)).join("<br>");
        li.innerHTML = '<div class="head"><span></span><strong></strong></div><div class="lines"></div>';
        $(".head span", li).textContent = when + " · " + o.order_id.slice(-4);
        $(".head strong", li).textContent = money(o.total);
        $(".lines", li).innerHTML = lines;
        ul.appendChild(li);
      });
    } catch (e) { /* ignore */ }
  }

  /* ---------------- 启动 ---------------- */
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }

  renderCart();
  renderGallery();
  switchView("cashier");
  loadHealth();
  setInterval(loadHealth, 30000);
  startLive();                       // 打开即自动开摄像头

  window.__sm = { live, state, switchView, startLive, clearCart,
                  onFrame, pending, queuePending, commitPending, dropPending };
})();
