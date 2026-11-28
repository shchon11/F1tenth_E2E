"""후보 지도 원본의 픽셀 값 분포와 yaml 요약(읽기만)."""
import sys, os, yaml, numpy as np
from PIL import Image
for y in sys.argv[1:]:
    m = yaml.safe_load(open(y))
    img = m["image"]; p = img if os.path.isabs(img) else os.path.join(os.path.dirname(y), img)
    if not os.path.exists(p):
        for b in (os.path.splitext(p)[0], os.path.splitext(y)[0]):
            for e in (".pgm", ".png", ".tiff"):
                if os.path.exists(b + e): p = b + e; break
            if os.path.exists(p): break
    im = Image.open(p); mode = im.mode
    a = np.array(im.convert("L"))
    v, c = np.unique(a, return_counts=True)
    top = sorted(zip(c, v), reverse=True)[:6]
    print(os.path.relpath(y, "/data/tenth/map_candidates"), mode, a.shape, "res", m.get("resolution"), "org", m.get("origin"),
          "neg", m.get("negate"), "occ", m.get("occupied_thresh"), "free", m.get("free_thresh"), "mode", m.get("mode"),
          "| top", [(int(vv), round(cc / a.size, 3)) for cc, vv in top])
