# -*- coding: utf-8 -*-
"""在 dist 启动说明里补一段“实拍商品已入库”。"""
P = r"C:\Users\芦靖琪\Desktop\智慧商超\dist\智慧商超\启动说明.txt"
MARK = "【已入库的实拍商品】"
TXT = """
【已入库的实拍商品】
SKU027 光明新鲜牧场牛乳950ml   ¥9.90
SKU028 新希望华西高钙鲜牛乳900ml ¥9.90
SKU029 心相印茶语经典手帕纸     ¥1.00
SKU030 维达抽纸               ¥4.00
（商品库共 27 个 SKU，收银页、商品库页都能看到）

【显卡被占用时】
如果已经打开了 Ollama 等本地大模型，显存可能被占满，
本程序会启动失败。先让 Ollama 卸载模型（或关掉）再启动本程序。
Ollama 卸载：请求 http://127.0.0.1:11434/api/generate ，
body {"model":"模型名","keep_alive":0}，模型下次用到会自动重新加载。
"""
s = open(P, encoding="utf-8").read()
if MARK in s:
    print("already present")
else:
    with open(P, "a", encoding="utf-8") as f:
        f.write(TXT)
    print("appended")
