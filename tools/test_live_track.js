/* 用真实 app.js 跑实时链路的回归：轨迹归并 / 去重 / 待确认。
   跑法：node tools\test_live_track.js
   目的：两瓶一模一样的饮料要算 2 件；一件抖动 5 帧只能算 1 件。 */
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const FILE = path.join(__dirname, "..", "app", "static", "app.js");
const code = fs.readFileSync(FILE, "utf8");

/* ---------- 极简 DOM 桩：任何属性/方法都返回自身，够这段 UI 代码跑起来 ---------- */
function fakeEl() {
  const el = {
    textContent: "", innerHTML: "", value: "", src: "", className: "",
    width: 0, height: 0, dataset: {}, children: [],
    style: new Proxy({}, { get: () => "", set: () => true }),
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    appendChild(c) { this.children.push(c); return c; },
    addEventListener() {}, removeEventListener() {}, focus() {}, click() {}, play() { return Promise.resolve(); },
    querySelector() { return fakeEl(); }, querySelectorAll() { return []; },
    getContext() {
      return new Proxy({}, {
        get: (t, k) => {
          if (k === "canvas") return el;
          if (k === "measureText") return () => ({ width: 20 });
          return () => {};
        },
      });
    },
    toBlob(cb) { cb(null); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 }; },
  };
  return el;
}

const doc = {
  querySelector: () => fakeEl(),
  querySelectorAll: () => [],
  createElement: () => fakeEl(),
  getElementById: () => fakeEl(),
  addEventListener() {},
  hidden: false,
  body: fakeEl(),
};
const sandbox = {
  console, setTimeout: () => 0, clearTimeout: () => {}, setInterval: () => 0, clearInterval: () => {},
  requestAnimationFrame: () => 0, performance: { now: () => Date.now() },
  document: doc,
  location: { search: "", href: "http://127.0.0.1:8000/" },
  navigator: { serviceWorker: { register: () => Promise.resolve() }, mediaDevices: null },
  fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({ ok: true, items: [] }) }),
  URLSearchParams, FormData: class { append() {} }, Date, Math, Number, JSON, String, Array, Object,
  alert: () => {}, localStorage: { getItem: () => null, setItem() {} },
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
sandbox.addEventListener = () => {};
sandbox.removeEventListener = () => {};
sandbox.scrollTo = () => {};
sandbox.matchMedia = () => ({ matches: false, addEventListener() {} });
sandbox.innerWidth = 400;
sandbox.innerHeight = 800;
vm.createContext(sandbox);
vm.runInContext(code, sandbox, { filename: "app.js" });

const sm = sandbox.window.__sm;
if (!sm) { console.error("没有拿到调试句柄"); process.exit(1); }

const A = { sku_id: "SKU019", name: "雪碧330ml罐装", price: 3.0, status: "matched", score: 0.86, margin: 0.12, bbox: [100, 100, 200, 300], cover: "" };
const B = { sku_id: "SKU001", name: "乐事薯片(原味)", price: 6.5, status: "matched", score: 0.83, margin: 0.09, bbox: [400, 120, 520, 320], cover: "" };

function frame(items, w = 1280, h = 720) {
  sm.onFrame({ items, w, h, elapsed: 0.25, count: items.length }, 0.26);
}
function qty() { return sm.pending.reduce((s, p) => s + p.qty, 0); }
function reset() { sm.pending.length = 0; sm.live.tracks.length = 0; sm.live.recentAdded.length = 0; sm.live.cooldown = 0; }

function check(name, got, want) {
  const ok = got === want;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}: ${got}（期望 ${want}）`);
  if (!ok) process.exitCode = 1;
}

// 1) 一件商品稳定 5 帧 → 1 件
reset();
for (let i = 0; i < 5; i++) frame([A]);
check("单件稳定 5 帧", qty(), 1);

// 2) 两瓶一模一样的饮料 → 2 件
reset();
for (let i = 0; i < 5; i++) frame([A, { ...A, bbox: [700, 100, 800, 300] }]);
check("两瓶同款并排", qty(), 2);

// 3) 两个不同商品 → 2 件
reset();
for (let i = 0; i < 5; i++) frame([A, B]);
check("两个不同商品", qty(), 2);

// 4) 一件商品手抖、框轻轻移动 → 仍 1 件
reset();
const jitter = [[100, 100, 200, 300], [104, 98, 204, 302], [99, 103, 198, 305], [103, 100, 203, 301], [101, 99, 201, 299]];
for (const b of jitter) frame([{ ...A, bbox: b }]);
check("手抖轻移 5 帧", qty(), 1);

// 5) 同一件被切成上下两块（拼在一起）→ 1 件
reset();
const top = [100, 100, 220, 210], bottom = [100, 214, 220, 320];
for (let i = 0; i < 5; i++) frame([{ ...A, bbox: top }, { ...A, bbox: bottom }]);
check("一件被切成两块", qty(), 1);

// 6) 未注册商品不进待确认
reset();
for (let i = 0; i < 5; i++) frame([{ ...A, status: "unknown", score: 0.4 }]);
check("未注册不入待确认", qty(), 0);

// 6b) 实时里“把握不足”的低分命中（服务端决胜头补判）不进待确认
reset();
for (let i = 0; i < 5; i++) frame([{ ...B, score: 0.47, margin: 0.056 }]);
check("低分命中不入待确认", qty(), 0);

// 6c) 同一件商品从糊到清楚：分数上来后仍算 1 件
reset();
for (let i = 0; i < 5; i++) frame([{ ...B, score: 0.47 }]);
for (let i = 0; i < 5; i++) frame([{ ...B, score: 0.78 }]);
check("先糊后清只算一件", qty(), 1);

// 7) 确认后待确认清空、购物车增加
reset();
for (let i = 0; i < 5; i++) frame([A, B]);
sm.commitPending(sm.pending.slice());
check("确认后待确认清零", qty(), 0);
check("确认后购物车件数", sm.state.cart.reduce((s, c) => s + c.qty, 0), 2);
