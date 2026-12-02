FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# OpenCV 需要的系统库 + 下载工具
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ① CPU 版 torch，比默认 CUDA 版省约 2 GB
RUN pip install --no-cache-dir torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu

# ② 运行时依赖。requirements.txt 里的 pyinstaller / playwright / onnx
#    是打包和端侧导出用的，服务本身不需要，这里不装
RUN pip install --no-cache-dir \
        "flask>=3.0" \
        "ultralytics>=8.0" \
        "opencv-python>=4.8" \
        "numpy>=1.24" \
        "pillow>=10.0" \
        "cryptography>=41" \
        "qrcode[pil]>=7.4" \
        "requests>=2.28"

COPY . .

# ③ 构建时把检测器权重和预置商品库打进镜像（重启不丢）
#    这两个文件被 .gitignore 排除，需从 GitHub Release 拉取
RUN mkdir -p app/models app/data \
    && curl -fsSL -o app/models/yolo_product.pt \
       https://github.com/Ginchi01/smart-retail-vision/releases/download/v1.0-models/yolo_product.pt \
    && curl -fsSL -o app/data/smartmarket.db \
       https://github.com/Ginchi01/smart-retail-vision/releases/download/v1.0-models/smartmarket.db \
    && chmod -R 777 app/data app/models

EXPOSE 7860

CMD ["sh", "-c", "python app/server.py --host 0.0.0.0 --port ${PORT} --ssl-port 0"]
