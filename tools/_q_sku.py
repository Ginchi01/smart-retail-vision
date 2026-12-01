import sqlite3

c = sqlite3.connect(r"C:\Users\芦靖琪\Desktop\桌面总文件夹\智慧商超\app\data\smartmarket.db")
rows = c.execute(
    "select s.sku_id, s.name, s.price, x.n from sku s join "
    "(select sku_id, count(*) n from feature group by sku_id) x on s.sku_id=x.sku_id "
    "where s.sku_id in ('SKU004','SKU009','SKU010','SKU011','SKU012','SKU017','SKU021','SKU025','SKU027') "
    "order by s.sku_id"
).fetchall()
for r in rows:
    print(r)
