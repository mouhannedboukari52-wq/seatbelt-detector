from ultralytics import YOLO
from pathlib import Path
from collections import Counter
import shutil

MODEL = "models/seatbelt_v1.pt"
SPLIT = "val"          # use "val" for more images (304)
img_dir = Path(f"dataset/images/{SPLIT}")
lbl_dir = Path(f"dataset/labels/{SPLIT}")

model = YOLO(MODEL)

def gt_label(txt):
    classes = {int(l.split()[0]) for l in txt.read_text().splitlines() if l.strip()}
    return "seatbelt" if 1 in classes else "no_seatbelt"

def decide(belt, ws, hi, lo, ws_min=0.5):
    if belt >= hi:
        return "seatbelt"
    if ws < ws_min:
        return "uncertain"
    if belt < lo:
        return "no_seatbelt"
    return "uncertain"

rows = []
for img in sorted(img_dir.glob("*.jpg")):
    r = model.predict(img, imgsz=960, conf=0.05, verbose=False)[0]
    belt = max([float(b.conf) for b in r.boxes if int(b.cls) == 1], default=0.0)
    ws = max([float(b.conf) for b in r.boxes if int(b.cls) == 2], default=0.0)
    rows.append((img, gt_label(lbl_dir / f"{img.stem}.txt"), belt, ws))

print(f"{len(rows)} images in {SPLIT}")
for hi, lo in [(0.5, 0.2), (0.6, 0.2), (0.5, 0.1), (0.7, 0.3)]:
    c = Counter((gt, decide(b, w, hi, lo)) for _, gt, b, w in rows)
    print(f"\nhi={hi} lo={lo}")
    for gt in ("seatbelt", "no_seatbelt"):
        print(f"  truth={gt:12}", {p: c[(gt, p)] for p in ("seatbelt", "no_seatbelt", "uncertain")})

out = Path("results/mismatches")
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
for img, gt, b, w in rows:
    pred = decide(b, w, 0.5, 0.2)
    if pred != gt and pred != "uncertain":
        shutil.copy(img, out / f"truth-{gt}__pred-{pred}__{img.name}")
print("\nwrong-answer images saved to results/mismatches")
