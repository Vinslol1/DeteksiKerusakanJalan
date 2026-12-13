#!/usr/bin/env python3
"""
prepare_dataset.py — Persiapan subset RDD2022 untuk deteksi kerusakan jalan (Track B).

Alur:
  1. (opsional) Unduh RDD2022 resmi dari FigShare (CC BY 4.0, ~13.3 GB).
  2. Ekstrak hanya negara yang dipilih (folder train berlabel).
  3. Parse anotasi Pascal VOC (XML) -> format YOLO (cx, cy, w, h ternormalisasi).
     Hanya 4 kelas utama RDD2022 dipakai: D00, D10, D20, D40. Label lain dicatat lalu dibuang.
  4. Split train/val/test per negara memakai *block split* (blok nama file berurutan),
     karena citra diambil berurutan dari kendaraan sehingga frame yang berdekatan mirip.
     Ini mengurangi data leakage dibanding split acak per citra.
  5. Cek near-duplicate antar split dengan dHash 64-bit (Hamming <= ambang).
  6. Tulis struktur YOLO (images/{split}, labels/{split}), data.yaml, manifest CSV,
     statistik JSON, dan log label yang dibuang.

Catatan penting: split test resmi RDD2022 TIDAK memiliki label, jadi tidak dipakai.
Split train/val/test pada proyek ini dibuat dari data train resmi yang berlabel.

Contoh:
  python prepare_dataset.py --download --zip /content/RDD2022.zip \
      --countries India China_MotorBike --out /content/rdd_yolo
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import shutil
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import PurePosixPath, Path
import xml.etree.ElementTree as ET

FIGSHARE_URL = "https://ndownloader.figshare.com/files/38030910"  # RDD2022_released_through_CRDDC2022.zip
FIGSHARE_SIZE = 13264172619  # byte, menurut API FigShare (artikel 21431547)

CLASSES = ["D00", "D10", "D20", "D40"]
CLASS_DESC = {
    "D00": "longitudinal crack",
    "D10": "transverse crack",
    "D20": "alligator crack",
    "D40": "pothole",
}
VALID_COUNTRIES = ["Japan", "India", "Czech", "Norway", "United_States", "China_MotorBike", "China_Drone"]
IMG_EXT = (".jpg", ".jpeg", ".png")


# ----------------------------------------------------------------------------- download
def download(zip_path: Path, url: str = FIGSHARE_URL) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if url == FIGSHARE_URL and zip_path.exists() and zip_path.stat().st_size == FIGSHARE_SIZE:
        print(f"[download] sudah ada & ukuran cocok: {zip_path}")
        return
    print(f"[download] mengunduh {url} -> {zip_path} (~13.3 GB, bisa 10-30 menit)")
    if shutil.which("wget"):
        cmd = ["wget", "-c", "-q", "--show-progress", "-O", str(zip_path), url]
    else:
        cmd = ["curl", "-L", "-C", "-", "-o", str(zip_path), url]
    subprocess.run(cmd, check=True)
    size = zip_path.stat().st_size
    if url == FIGSHARE_URL and size != FIGSHARE_SIZE:
        print(f"[download] PERINGATAN: ukuran {size} != {FIGSHARE_SIZE}. Jalankan ulang untuk melanjutkan unduhan.")


# ----------------------------------------------------------------------------- partial download (HTTP Range)
def _http_range(url: str, start: int, end: int | None = None):
    import urllib.request
    rng = f"bytes={start}-" if end is None else f"bytes={start}-{end}"
    req = urllib.request.Request(url, headers={"Range": rng, "User-Agent": "rdd-prep/1.0"})
    return urllib.request.urlopen(req, timeout=120)


def _remote_size(url: str) -> int:
    with _http_range(url, 0, 0) as r:
        if r.status != 206:
            raise OSError(f"server tidak mendukung HTTP Range (status {r.status})")
        cr = r.headers.get("Content-Range", "")  # bytes 0-0/12345
        return int(cr.rsplit("/", 1)[1])


def _fetch_span(url: str, f, start: int, end: int, tries: int = 5) -> None:
    """Unduh byte [start, end] ke file f pada offset yang sama (dengan retry & lanjut)."""
    import time
    pos = start
    for attempt in range(tries):
        try:
            with _http_range(url, pos, end) as r:
                if r.status != 206:
                    raise OSError(f"status {r.status}")
                f.seek(pos)
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    pos += len(chunk)
            if pos > end:
                return
        except OSError as e:
            print(f"[partial] retry {attempt + 1}/{tries} pada byte {pos}: {e}")
            time.sleep(3 * (attempt + 1))
    raise OSError(f"gagal mengunduh byte {start}-{end}")


def partial_download(url: str, countries: list[str], sparse_path: Path) -> Path:
    """Buat file zip 'sparse' berukuran penuh, tapi hanya isi central directory + member negara terpilih.
    Hasilnya bisa dibuka zipfile seperti zip biasa untuk member yang dipilih."""
    size = _remote_size(url)
    print(f"[partial] ukuran zip remote: {size / 1e9:.2f} GB; hanya bagian yang dibutuhkan yang diunduh")
    sparse_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sparse_path, "r+b" if sparse_path.exists() else "w+b") as f:
        f.truncate(size)
        tail = 8 << 20
        while True:  # ambil ekor zip sampai central directory lengkap
            _fetch_span(url, f, max(0, size - tail), size - 1)
            f.flush()
            try:
                with zipfile.ZipFile(sparse_path) as zf:
                    infos = zf.infolist()
                    cd_start = getattr(zf, "start_dir", None)
                break
            except (zipfile.BadZipFile, ValueError, OSError, NotImplementedError):
                if tail >= size:
                    raise
                tail *= 4
        offs = sorted(i.header_offset for i in infos)
        nxt = {o: (offs[k + 1] if k + 1 < len(offs) else (cd_start or size)) for k, o in enumerate(offs)}
        sel = sorted((i.header_offset, nxt[i.header_offset] - 1) for i in infos if _wanted_member(i.filename, countries))
        if not sel:
            raise SystemExit("[partial] tidak ada member yang cocok dengan negara terpilih. Jalankan --list-zip.")
        spans = []
        for a, b in sel:  # gabungkan rentang yang berdekatan (< 1 MB)
            if spans and a - spans[-1][1] <= (1 << 20):
                spans[-1][1] = max(spans[-1][1], b)
            else:
                spans.append([a, b])
        total = sum(b - a + 1 for a, b in spans)
        print(f"[partial] {len(sel)} member, {len(spans)} rentang, total {total / 1e9:.2f} GB")
        for k, (a, b) in enumerate(spans, 1):
            _fetch_span(url, f, a, b)
            print(f"[partial] rentang {k}/{len(spans)} selesai ({(b - a + 1) / 1e6:.0f} MB)")
    return sparse_path


# ----------------------------------------------------------------------------- extraction
def _country_of(path: str, countries: list[str]) -> str | None:
    parts = [p.lower() for p in PurePosixPath(path).parts]
    for c in countries:
        cl = c.lower()
        if cl in parts[:-1] or (parts and parts[-1] == cl):
            return c
        # zip bersarang seperti RDD2022_India.zip / India.zip
        if parts and parts[-1].endswith(".zip") and parts[-1][:-4] in (cl, f"rdd2022_{cl}"):
            return c
    return None


def _wanted_member(name: str, countries: list[str]) -> bool:
    if _country_of(name, countries) is None:
        return False
    return name.lower().endswith(".zip") or (_is_train_member(name) and name.lower().endswith(IMG_EXT + (".xml",)))


def _is_train_member(path: str) -> bool:
    parts = [p.lower() for p in PurePosixPath(path).parts]
    return "train" in parts


def extract_countries(zip_path: Path, countries: list[str], raw_dir: Path) -> dict[str, Path]:
    """Ekstrak file train (jpg/xml) negara terpilih. Menangani zip bersarang (zip di dalam zip)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = {}

    def _extract_from(zf: zipfile.ZipFile, prefix_country: str | None = None) -> None:
        names = zf.namelist()
        nested = [n for n in names if n.lower().endswith(".zip")]
        for n in nested:
            c = _country_of(n, countries)
            if c is None:
                continue
            print(f"[extract] zip bersarang: {n} -> {c}")
            with zf.open(n) as fh:
                data = io.BytesIO(fh.read())
            with zipfile.ZipFile(data) as inner:
                _extract_from(inner, prefix_country=c)
        cnt = Counter()
        for n in names:
            if n.endswith("/") or not n.lower().endswith(IMG_EXT + (".xml",)):
                continue
            c = prefix_country or _country_of(n, countries)
            if c is None or not _is_train_member(n):
                continue
            dest = raw_dir / c / PurePosixPath(n).name
            if dest.exists():
                cnt[c] += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(n) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            cnt[c] += 1
        for c, k in cnt.items():
            print(f"[extract] {c}: {k} file (jpg+xml)")
            out[c] = raw_dir / c

    with zipfile.ZipFile(zip_path) as zf:
        _extract_from(zf)
    missing = [c for c in countries if c not in out]
    if missing:
        sys.exit(f"[extract] GAGAL: tidak ada file train untuk {missing}. Cek struktur zip dengan --list-zip.")
    return out


# ----------------------------------------------------------------------------- parsing
def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size  # (w, h)


def parse_voc(xml_path: Path, img_path: Path, stats: dict) -> tuple[int, int, list]:
    """Kembalikan (w, h, boxes) dengan boxes = [(cls_id, xmin, ymin, xmax, ymax)] yang valid."""
    root = ET.parse(xml_path).getroot()
    w = h = 0
    size = root.find("size")
    if size is not None:
        try:
            w = int(float(size.findtext("width", "0")))
            h = int(float(size.findtext("height", "0")))
        except ValueError:
            w = h = 0
    real_w, real_h = image_size(img_path)
    if (w, h) != (real_w, real_h):
        if w and h:
            stats["size_mismatch"] += 1
        w, h = real_w, real_h
    boxes = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if bb is None:
            stats["no_bndbox"] += 1
            continue
        if name not in CLASSES:
            stats["dropped_labels"][name] += 1
            continue
        try:
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (TypeError, ValueError):
            stats["bad_coords"] += 1
            continue
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        cx1, cy1 = max(0.0, x1), max(0.0, y1)
        cx2, cy2 = min(float(w), x2), min(float(h), y2)
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            stats["clipped"] += 1
        if cx2 - cx1 < 1 or cy2 - cy1 < 1:
            stats["degenerate"] += 1
            continue
        boxes.append((CLASSES.index(name), cx1, cy1, cx2, cy2))
    return w, h, boxes


def to_yolo(w: int, h: int, boxes: list) -> list[str]:
    lines = []
    for c, x1, y1, x2, y2 in boxes:
        lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


# ----------------------------------------------------------------------------- split
def block_split(stems: list[str], val: float, test: float, block: int, seed: int) -> dict[str, tuple[str, int]]:
    """Bagi stem (sudah diurutkan) menjadi blok berurutan, acak blok, lalu isi test -> val -> train."""
    stems = sorted(stems)
    blocks = [stems[i:i + block] for i in range(0, len(stems), block)]
    rng = random.Random(seed)
    order = list(range(len(blocks)))
    rng.shuffle(order)
    n = len(stems)
    target = {"test": round(n * test), "val": round(n * val)}
    filled = {"test": 0, "val": 0}
    assign = {}
    for bi in order:
        if filled["test"] < target["test"]:
            sp = "test"
        elif filled["val"] < target["val"]:
            sp = "val"
        else:
            sp = "train"
        if sp != "train":
            filled[sp] += len(blocks[bi])
        for s in blocks[bi]:
            assign[s] = (sp, bi)
    return assign


# ----------------------------------------------------------------------------- near-duplicate check
def dhash(path: Path, size: int = 8) -> int:
    from PIL import Image
    with Image.open(path) as im:
        import numpy as np
        g = np.asarray(im.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    diff = (g[:, :-1] > g[:, 1:]).flatten()
    bits = 0
    for b in diff:
        bits = (bits << 1) | int(b)
    return bits


def cross_split_duplicates(hashes: dict[str, int], split_of: dict[str, str], thr: int) -> list[tuple]:
    import numpy as np
    keys = list(hashes)
    arr = np.array([hashes[k] for k in keys], dtype=np.uint64)
    sp = np.array([split_of[k] for k in keys])
    train_idx = np.where(sp == "train")[0]
    pairs = []
    try:
        popcount = np.bitwise_count  # numpy >= 2.0
    except AttributeError:
        lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        def popcount(x):
            return lut[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1)
    tr = arr[train_idx]
    for other in ("val", "test"):
        for i in np.where(sp == other)[0]:
            d = popcount(np.bitwise_xor(tr, arr[i]))
            hit = np.where(d <= thr)[0]
            for j in hit:
                pairs.append((keys[i], other, keys[train_idx[j]], int(d[j])))
    return pairs


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="Path RDD2022 zip resmi (FigShare).")
    ap.add_argument("--download", action="store_true", help="Unduh zip PENUH (~13.3 GB) dari FigShare ke --zip.")
    ap.add_argument("--partial", action="store_true",
                    help="Unduh hanya bagian zip untuk negara terpilih (HTTP Range). Otomatis fallback ke unduhan penuh.")
    ap.add_argument("--url", default=FIGSHARE_URL)
    ap.add_argument("--raw", type=Path, help="Folder hasil ekstraksi (default: <out>/_raw). Bisa juga folder yang sudah diekstrak manual: <raw>/<Negara>/*.jpg|xml")
    ap.add_argument("--list-zip", action="store_true", help="Tampilkan 60 entri pertama zip lalu keluar.")
    ap.add_argument("--countries", nargs="+", default=["India", "China_MotorBike"], choices=VALID_COUNTRIES)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--block", type=int, default=50, help="Ukuran blok citra berurutan untuk split anti-leakage.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-empty", action="store_true", default=True, help="Simpan citra tanpa objek sebagai background (default ya).")
    ap.add_argument("--dup-thr", type=int, default=4, help="Ambang Hamming dHash untuk near-duplicate.")
    ap.add_argument("--skip-dup-check", action="store_true")
    ap.add_argument("--drop-dups", action="store_true", help="Buang citra val/test yang near-duplicate dengan train.")
    args = ap.parse_args()

    if args.download or args.partial:
        if not args.zip:
            sys.exit("--download/--partial butuh --zip")
    if args.partial:
        marker = args.zip.with_suffix(".partial_ok")
        done = set(marker.read_text().split()) if marker.exists() else set()
        if not set(args.countries) <= done:
            try:
                partial_download(args.url, args.countries, args.zip)
                marker.write_text(" ".join(sorted(done | set(args.countries))))
            except OSError as e:
                print(f"[partial] gagal ({e}); beralih ke unduhan penuh ~13.3 GB")
                args.zip.unlink(missing_ok=True)
                download(args.zip, args.url)
        else:
            print(f"[partial] sudah ada untuk {sorted(done)}: {args.zip}")
    elif args.download:
        download(args.zip, args.url)
    if args.list_zip:
        with zipfile.ZipFile(args.zip) as zf:
            names = zf.namelist()
            print(f"{len(names)} entri; 60 pertama:")
            for n in names[:60]:
                print(n)
            print("zip bersarang:", [n for n in names if n.lower().endswith(".zip")][:20])
        return

    raw = args.raw or (args.out / "_raw")
    if args.zip:
        extract_countries(args.zip, args.countries, raw)

    stats = {"size_mismatch": 0, "no_bndbox": 0, "bad_coords": 0, "clipped": 0, "degenerate": 0,
             "dropped_labels": Counter(), "missing_xml": 0, "missing_img": 0}
    records = []  # dict per citra
    for c in args.countries:
        cdir = raw / c
        if not cdir.is_dir():
            print(f"[parse] lewati {c}: {cdir} tidak ada")
            continue
        imgs = {p.stem: p for p in cdir.iterdir() if p.suffix.lower() in IMG_EXT}
        xmls = {p.stem: p for p in cdir.iterdir() if p.suffix.lower() == ".xml"}
        stats["missing_xml"] += len(set(imgs) - set(xmls))
        stats["missing_img"] += len(set(xmls) - set(imgs))
        for stem in sorted(imgs):
            if stem in xmls:
                w, h, boxes = parse_voc(xmls[stem], imgs[stem], stats)
            else:
                w, h = image_size(imgs[stem])
                boxes = []
            if not boxes and not args.keep_empty:
                continue
            records.append({"stem": stem, "country": c, "img": imgs[stem], "w": w, "h": h, "boxes": boxes})
        print(f"[parse] {c}: {sum(r['country'] == c for r in records)} citra")

    if not records:
        sys.exit("Tidak ada data. Periksa --zip/--raw.")

    # split per negara
    split_of, block_of = {}, {}
    for c in args.countries:
        stems = [r["stem"] for r in records if r["country"] == c]
        if not stems:
            continue
        a = block_split(stems, args.val, args.test, args.block, args.seed)
        for s, (sp, b) in a.items():
            split_of[s], block_of[s] = sp, f"{c}_{b}"

    # near-duplicate check
    dups = []
    if not args.skip_dup_check:
        print("[dup] menghitung dHash ...")
        hashes = {r["stem"]: dhash(r["img"]) for r in records}
        dups = cross_split_duplicates(hashes, split_of, args.dup_thr)
        print(f"[dup] pasangan near-duplicate lintas split (Hamming <= {args.dup_thr}): {len(dups)}")

    if dups and args.drop_dups:
        drop = {d[0] for d in dups}
        records = [r for r in records if r["stem"] not in drop]
        print(f"[dup] {len(drop)} citra val/test yang mirip citra train dibuang (--drop-dups)")

    # tulis struktur YOLO
    for d in ("images", "labels"):  # hindari file sisa dari run sebelumnya
        shutil.rmtree(args.out / d, ignore_errors=True)
    for sp in ("train", "val", "test"):
        (args.out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    per = defaultdict(lambda: Counter())
    box_rows = []
    for r in records:
        sp = split_of[r["stem"]]
        dst = args.out / "images" / sp / r["img"].name
        if not dst.exists():
            try:
                os.link(r["img"], dst)
            except OSError:
                shutil.copy2(r["img"], dst)
        (args.out / "labels" / sp / f"{r['stem']}.txt").write_text("\n".join(to_yolo(r["w"], r["h"], r["boxes"])) + ("\n" if r["boxes"] else ""))
        key = (sp, r["country"])
        per[key]["images"] += 1
        per[key]["background_images"] += int(not r["boxes"])
        for cid, x1, y1, x2, y2 in r["boxes"]:
            per[key][CLASSES[cid]] += 1
            box_rows.append([r["stem"], r["country"], sp, CLASSES[cid], r["w"], r["h"], round(x2 - x1, 1), round(y2 - y1, 1)])

    # output metadata
    (args.out / "data.yaml").write_text(
        f"# RDD2022 subset: {', '.join(args.countries)} | block={args.block} seed={args.seed}\n"
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {n}  # {CLASS_DESC[n]}\n" for i, n in enumerate(CLASSES)))
    with open(args.out / "split_manifest.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["stem", "country", "split", "block", "width", "height", "n_boxes"])
        for r in records:
            wr.writerow([r["stem"], r["country"], split_of[r["stem"]], block_of[r["stem"]], r["w"], r["h"], len(r["boxes"])])
    with open(args.out / "boxes.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["stem", "country", "split", "class", "img_w", "img_h", "box_w", "box_h"])
        wr.writerows(box_rows)
    with open(args.out / "near_duplicates.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["stem", "split", "train_match", "hamming"])
        wr.writerows(dups)
    summary = {
        "countries": args.countries, "seed": args.seed, "block": args.block,
        "ratios": {"val": args.val, "test": args.test},
        "per_split_country": {f"{sp}/{c}": dict(v) for (sp, c), v in sorted(per.items())},
        "totals": {sp: dict(sum((v for (s, _), v in per.items() if s == sp), Counter())) for sp in ("train", "val", "test")},
        "quality": {k: (dict(v) if isinstance(v, Counter) else v) for k, v in stats.items()},
        "near_duplicates_cross_split": len(dups),
        "near_duplicates_dropped": bool(args.drop_dups and dups),
    }
    (args.out / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["totals"], indent=2))
    print(f"[selesai] {args.out}/data.yaml")


if __name__ == "__main__":
    main()
