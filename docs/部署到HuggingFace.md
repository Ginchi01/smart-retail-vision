# 部署到 Hugging Face Spaces（免费公网 https）

> 目标：得到一个永久网址，别人点开就能用，摄像头也能直接调
> 成本：0 元｜耗时：首次约 15 分钟（主要是等镜像构建）

---

## 一、为什么需要两个额外文件

运行时依赖两个**不在仓库里**的文件（被 `.gitignore` 排除）：

| 文件 | 大小 | 作用 |
|---|---|---|
| `app/models/yolo_product.pt` | 6.2 MB | YOLOv8 检测器权重，缺了启动就报错 |
| `app/data/smartmarket.db` | 6.6 MB | 已含 28 个 SKU + 224 条特征的商品库 |

`dataset/registration2/` 那 76 MB 注册图**不需要**上公网 —— 特征已经在 `smartmarket.db` 里了。

两个文件合计 12.8 MB，放 GitHub Release 即可。

---

## 二、第一步：建 Release（必须先做）

```
1. 打开 https://github.com/Ginchi01/smart-retail-vision/releases
2. Create a new release
3. Tag: v1.0-models
4. 标题: 运行所需模型与商品库
5. 上传两个附件：
   app/models/yolo_product.pt
   app/data/smartmarket.db
6. Publish release
```

发布后确认这两个地址能下载（浏览器直接打开应开始下载）：

```
https://github.com/Ginchi01/smart-retail-vision/releases/download/v1.0-models/yolo_product.pt
https://github.com/Ginchi01/smart-retail-vision/releases/download/v1.0-models/smartmarket.db
```

---

## 三、第二步：建 Space

```
1. 注册 https://huggingface.co （邮箱即可）
2. 右上头像 → New Space
3. Space name: smart-retail-vision
4. License: MIT
5. SDK: Docker
6. Hardware: CPU basic · 2 vCPU · 16 GB —— FREE
7. Public
8. Create Space
```

---

## 四、第三步：给 Space 加 README 头部

HF 靠 README 顶部的 YAML 认项目类型。**在 Space 仓库的 README.md 最顶端加**（前面不能有空行）：

```yaml
---
title: 智慧商超 AI 视觉结算
emoji: 🛒
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---
```

⚠️ **这段只加在 HF Space 的 README 里，不要加到 GitHub 仓库的 README**（那边不需要，加了会很怪）。

---

## 五、第四步：推代码到 Space

```powershell
cd "C:\Users\芦靖琪\Desktop\桌面总文件夹\智慧商超"

# 加一个 space 远程（换成你的 HF 用户名）
git remote add space https://huggingface.co/spaces/你的用户名/smart-retail-vision

# 推
git push space main
```

**弹密码时不要输密码，输 HF 的 Access Token：**
```
https://huggingface.co/settings/tokens → New token → Write 权限
```

**如果 Space 仓库里已经自动生成了 README/Dockerfile 导致冲突：**
```powershell
git push space main --force
```

---

## 六、第五步：等构建

Space 页面 → `Logs` 标签页，会看到：

```
Building...
  → pip install torch（CPU 版，约 1 GB）
  → pip install ultralytics / opencv ...
  → curl 下载 yolo_product.pt 和 smartmarket.db
Running
```

**首次约 10–15 分钟**（装 torch 慢）。之后改代码重建会快很多（有层缓存）。

**成功后网址：**
```
https://你的用户名-smart-retail-vision.hf.space
```

---

## 七、验证清单

打开网址后确认：

- [ ] 页面正常加载（收银台界面）
- [ ] 「商品库」显示 28 个 SKU
- [ ] 上传一张测试图，能识别出商品名和价格
- [ ] 手机打开同一网址，能调起摄像头

---

## 八、已知限制（写进 README 的"已知边界"更显专业）

| 限制 | 说明 |
|---|---|
| **CPU 推理慢** | 单张图约 1–3 秒（本机 GPU 约 0.1 秒） |
| **免费层会休眠** | 约 48 小时无访问进入休眠，下次访问需等约 30 秒唤醒 |
| **数据会重置** | 新注册的商品、新订单在 Space 重启后丢失（db 是构建时烤进镜像的） |
| **不支持 GPU** | 免费层只有 CPU；GPU 层需付费 |
| **内网穿透不需要** | HF 自带 HTTPS，手机摄像头可直接用 |

---

## 九、本地 Docker 验证（可选）

想在本地先确认 Dockerfile 没问题：

```powershell
cd "C:\Users\芦靖琪\Desktop\桌面总文件夹\智慧商超"
docker build -t smart-retail .
docker run --rm -p 7860:7860 smart-retail
# 打开 http://127.0.0.1:7860
```

⚠️ 本地构建同样需要 Release 已存在（Dockerfile 里的 curl）。

---

## 十、如果不想用 HF 的替代方案

| 方案 | 成本 | 网址 | 说明 |
|---|---|---|---|
| **阿里云/腾讯云学生机** | 约 10–30 元/月 | 自己的 IP | Docker 一样跑，但要自己配 HTTPS 证书才能调摄像头 |
| **GitHub Codespaces** | 免费 60h/月 | 临时网址 | 适合先验证，关了就没 |

**摄像头的硬约束：浏览器只在 HTTPS 或 localhost 下允许调摄像头。**
**HF Spaces 自带 HTTPS，这就是它比自建服务器省事的原因。**
