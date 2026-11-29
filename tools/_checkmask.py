import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cat = json.load(open(os.path.join(ROOT, "dataset", "catalog.json"), encoding="utf-8"))
for c in cat:
    p = os.path.join(ROOT, "dataset", c["dir"], c["sku_id"] + "_mask.png")
    m = cv2.imdecode(np.fromfile(p, np.uint8), 0)
    fill = float((m > 0).mean())
    border = float(np.mean([(m[0] > 0).mean(), (m[-1] > 0).mean(),
                            (m[:, 0] > 0).mean(), (m[:, -1] > 0).mean()]))
    print("%s %-9s fill=%.3f border=%.3f" % (c["sku_id"], c["dir"], fill, border))
    cv2.imwrite(os.path.join(ROOT, "dataset", "_maskprev_" + c["sku_id"] + ".png"), m)
