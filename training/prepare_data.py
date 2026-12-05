"""Merge raw datasets into one clean detection dataset (YOLO format) with classes car / plate.

Put each downloaded dataset in its own folder under data/raw/, e.g.
    data/raw/mendeley/        (YOLO export: data.yaml + images/ + labels/)
    data/raw/roboflow_xyz/    (Roboflow "YOLOv8" export)
    data/raw/dashcam/         (lecturer's images annotated with LabelImg -> Pascal VOC .xml)
then run
    python training/prepare_data.py

What it does
  1. Reads YOLO (class names from data.yaml) and Pascal VOC .xml annotations.
  2. Maps class names to car / plate (anything with "plate" -> plate, car/vehicle/... -> car); other
     classes (e.g. single characters) are dropped and reported.
  3. Removes near-duplicate images across all sources with a 64-bit difference hash (dHash).
  4. Splits 70 / 10 / 20 into train / val / test. Roboflow augmentations of the same photo
     ("name_jpg.rf.<hash>.jpg") are kept in the same split so the test set never leaks.
  5. Writes data/detection/{train,val,test}/{images,labels} and data/detection/data.yaml.
"""
import argparse
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

from common import CLASSES, DATA, DET_DIR, IMG_EXT

PLATE_WORDS = ("plate", "license", "licence", "carplate", "numberplate", "lp")
VEHICLE_WORDS = ("car", "vehicle", "truck", "bus", "van", "suv", "taxi", "motorcycle", "motorbike", "lorry")


def map_class(name: str):
    n = re.sub(r"[^a-z]", "", str(name).lower())
    if any(w in n for w in PLATE_WORDS[:-1]) or n == "lp":
        return 1
    if any(n == w or n.startswith(w) for w in VEHICLE_WORDS):
        return 0
    return None


# ---------------------------------------------------------------- readers
def find_image(folder: Path, stem: str):
    for ext in IMG_EXT + tuple(e.upper() for e in IMG_EXT):
        p = folder / (stem + ext)
        if p.exists():
            return p
    return None


def read_yolo_source(src: Path, dropped: Counter):
    """Yields (image_path, [(cls, cx, cy, w, h)]) for every YOLO label file under src."""
    names = None
    for y in list(src.rglob("data.yaml")) + list(src.rglob("*.yaml")):
        try:
            cfg = yaml.safe_load(y.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and "names" in cfg:
                names = cfg["names"]
                names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
                break
        except Exception:
            continue
    if names is None:
        print(f"  ! {src.name}: YOLO labels but no data.yaml with class names - skipped")
        return
    mapping = {i: map_class(n) for i, n in names.items()}
    for lbl in src.rglob("*.txt"):
        if "labels" not in (lbl.parent.name, lbl.parent.parent.name) or lbl.name == "classes.txt":
            continue
        # Roboflow layout: <split>/labels/x.txt + <split>/images/x.jpg
        # Ultralytics layout: labels/<split>/x.txt + images/<split>/x.jpg
        img = (find_image(lbl.parent.parent / "images", lbl.stem)
               or find_image(lbl.parent.parent.parent / "images" / lbl.parent.name, lbl.stem))
        if img is None:
            continue
        boxes = []
        for line in lbl.read_text().splitlines():
            p = line.split()
            if len(p) != 5:  # polygons / segments are skipped
                continue
            c = mapping.get(int(p[0]))
            if c is None:
                dropped[names.get(int(p[0]), p[0])] += 1
                continue
            boxes.append((c, *map(float, p[1:])))
        yield img, boxes


def read_voc_source(src: Path, dropped: Counter):
    """Yields (image_path, boxes) for every Pascal VOC .xml (LabelImg / legacy SSD format)."""
    for xml in src.rglob("*.xml"):
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError:
            continue
        if root.tag != "annotation":
            continue
        fname = root.findtext("filename") or xml.stem
        img = None
        for folder in (xml.parent, xml.parent.parent / "images", xml.parent.parent / "JPEGImages"):
            img = find_image(folder, Path(fname).stem)
            if img:
                break
        if img is None:
            continue
        size = root.find("size")
        w = float(size.findtext("width") or 0) if size is not None else 0
        h = float(size.findtext("height") or 0) if size is not None else 0
        if not w or not h:
            h, w = cv2.imread(str(img)).shape[:2]
        boxes = []
        for obj in root.findall("object"):
            name = obj.findtext("name", "")
            c = map_class(name)
            if c is None:
                dropped[name] += 1
                continue
            b = obj.find("bndbox")
            x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            boxes.append((c, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
        yield img, boxes


# ---------------------------------------------------------------- dedup
def dhash(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


class Deduper:
    """Near-duplicate filter. 4 bands of 16 bits: hashes within Hamming distance 3 share a band."""

    def __init__(self, max_dist: int = 3):
        self.max_dist = max_dist
        self.bands = [defaultdict(list) for _ in range(4)]

    def is_duplicate(self, h: int) -> bool:
        keys = [(h >> (16 * i)) & 0xFFFF for i in range(4)]
        for band, key in zip(self.bands, keys):
            for other in band.get(key, ()):
                if bin(h ^ other).count("1") <= self.max_dist:
                    return True
        for band, key in zip(self.bands, keys):
            band[key].append(h)
        return False


def copy_image(src: Path, dst: Path, max_size: int):
    """Copy as JPEG, downscaling very large photos (phone pictures are often 4000+ px wide)."""
    img = cv2.imread(str(src))
    h, w = img.shape[:2]
    if max(h, w) > max_size:
        f = max_size / max(h, w)
        img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def group_key(source: str, path: Path) -> str:
    """Roboflow augmentations share the part before '.rf.' -> keep them in one split."""
    return f"{source}/{path.name.split('.rf.')[0].rsplit('_', 1)[0] if '.rf.' in path.name else path.stem}"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(DATA / "raw"), help="folder containing one sub-folder per dataset")
    ap.add_argument("--split", default="0.7,0.1,0.2", help="train,val,test fractions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-empty", action="store_true", help="keep images with no car/plate boxes (negatives)")
    ap.add_argument("--max-size", type=int, default=1600,
                    help="downscale images whose longest side is larger (YOLO labels are relative, so they stay valid)")
    args = ap.parse_args()

    raw = Path(args.raw)
    sources = [d for d in sorted(raw.iterdir()) if d.is_dir()] if raw.exists() else []
    if not sources:
        raise SystemExit(f"No datasets found. Put each dataset in its own folder under {raw}")

    dedup, dropped = Deduper(), Counter()
    groups = defaultdict(list)  # group key -> [(src name, image, boxes)]
    stats = Counter()
    for src in sources:
        n_before = stats["images"]
        has_xml = any(src.rglob("*.xml"))
        reader = read_voc_source if has_xml and not any(src.rglob("labels/*.txt")) else read_yolo_source
        for img, boxes in reader(src, dropped):
            stats["read"] += 1
            if not boxes and not args.keep_empty:
                stats["no_boxes"] += 1
                continue
            h = dhash(img)
            if h is None:
                continue
            if dedup.is_duplicate(h):
                stats["duplicates"] += 1
                continue
            groups[group_key(src.name, img)].append((src.name, img, boxes))
            stats["images"] += 1
            for b in boxes:
                stats[CLASSES[b[0]]] += 1
        print(f"  {src.name:30s} {stats['images'] - n_before:6d} images ({reader.__name__.split('_')[1].upper()})")

    keys = sorted(groups)
    random.Random(args.seed).shuffle(keys)
    fr = [float(x) for x in args.split.split(",")]
    n = len(keys)
    cut1, cut2 = int(fr[0] * n), int((fr[0] + fr[1]) * n)
    split_of = {k: ("train" if i < cut1 else "val" if i < cut2 else "test") for i, k in enumerate(keys)}

    if DET_DIR.exists():
        shutil.rmtree(DET_DIR)
    counts = Counter()
    for k, items in groups.items():
        split = split_of[k]
        for src_name, img, boxes in items:
            (DET_DIR / split / "images").mkdir(parents=True, exist_ok=True)
            (DET_DIR / split / "labels").mkdir(parents=True, exist_ok=True)
            name = f"{src_name}__{img.stem}"
            copy_image(img, DET_DIR / split / "images" / (name + ".jpg"), args.max_size)
            (DET_DIR / split / "labels" / (name + ".txt")).write_text(
                "".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in boxes))
            counts[split] += 1

    (DET_DIR / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(DET_DIR.resolve()), "train": "train/images", "val": "val/images", "test": "test/images",
         "names": dict(enumerate(CLASSES))}, sort_keys=False))

    print(f"\nRead {stats['read']} annotated images; kept {stats['images']} "
          f"(removed {stats['duplicates']} near-duplicates, {stats['no_boxes']} without car/plate boxes)")
    print(f"Boxes: {stats['car']} car, {stats['plate']} plate")
    print(f"Split: {dict(counts)}  ->  {DET_DIR / 'data.yaml'}")
    if dropped:
        print("Dropped classes:", dict(dropped.most_common(15)))


if __name__ == "__main__":
    main()
