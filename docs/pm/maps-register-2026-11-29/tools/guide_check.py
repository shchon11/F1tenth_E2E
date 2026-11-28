"""경로 파일(x, y가 앞 두 열, 머리줄·# 주석 허용)이 정리한 차로 안에 얼마나 들어가는지, 방향(부호 면적)은? (읽기만)
실행: .venv/bin/python -I guide_check.py <정리본 yaml> <csv ...>"""
import os, sys
_US = os.path.expanduser("~/.local/lib/python3.10/site-packages")
if os.path.isdir(_US) and _US not in sys.path:
    sys.path.insert(next((k for k, p in enumerate(sys.path) if p.endswith("site-packages")), len(sys.path)), _US)
import numpy as np, yaml
from PIL import Image


def load_xy(p):
    """x, y 열: 머리줄(주석 줄이어도)에 x_m·y_m이 있으면 그 열, 없으면 앞 두 열."""
    rows, cx, cy = [], 0, 1
    for line in open(p, errors="ignore"):
        s = line.strip().replace(";", ",").replace("\t", ",")
        if not s:
            continue
        names = [q.strip().lstrip("#").strip() for q in s.split(",")]
        if "x_m" in names and "y_m" in names:
            cx, cy = names.index("x_m"), names.index("y_m")
            continue
        if s.startswith("#"):
            continue
        parts = [q.strip() for q in s.split(",") if q.strip() != ""]
        try:
            rows.append([float(parts[cx]), float(parts[cy])])
        except (ValueError, IndexError):
            continue
    return np.asarray(rows, float)


def main():
    m = yaml.safe_load(open(sys.argv[1]))
    img = np.flipud(np.array(Image.open(os.path.join(os.path.dirname(sys.argv[1]), m["image"])).convert("L")))
    lane = img == 254
    res = float(m["resolution"]); ox, oy = m["origin"][:2]
    for p in sys.argv[2:]:
        xy = load_xy(p)
        if len(xy) < 5:
            print(os.path.basename(p), "점 부족"); continue
        j = np.floor((xy[:, 0] - ox) / res).astype(int); i = np.floor((xy[:, 1] - oy) / res).astype(int)
        ok = (i >= 0) & (i < lane.shape[0]) & (j >= 0) & (j < lane.shape[1])
        inl = np.zeros(len(xy), bool); inl[ok] = lane[i[ok], j[ok]]
        a = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
        L = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        gap = np.linalg.norm(xy[0] - xy[-1])
        print(f"{os.path.basename(p)[:70]:70s} n={len(xy):5d} in_lane={inl.mean():.3f} dir={'ccw' if a > 0 else 'cw'} len={L:.1f} close_gap={gap:.2f}")


if __name__ == "__main__":
    main()
