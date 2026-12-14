"""Relabel classifier-selected IR solar_panel objects as hotspot (r08). Never uploads.

Only label and reason of the selected objects change; EO, polygons and every
other object stay as in --base.  The result is self-verified and checked with
make_submission.check; a manifest is written next to the output.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.reason_l1 import HOTSPOT_L1
from common import submission_format as make_submission

REASON = "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"
assert REASON == HOTSPOT_L1[1], "reason differs from L1 B sentence"
DEFAULT_RANGE = ROOT / "assets/reference/ir_image_range.csv"
TEST_LIST = ROOT / "assets/reference/test_images.csv"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_scores(path, score_col):
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for c in ("image_key", "obj_idx", score_col):
            if c not in (reader.fieldnames or []):
                raise ValueError(f"scores csv lacks column {c!r}")
        for r in reader:
            rows.append((r["image_key"], int(r["obj_idx"]), float(r[score_col])))
    seen = set()
    for key, idx, s in rows:
        if (key, idx) in seen:
            raise ValueError(f"duplicate score row {key} #{idx}")
        if s != s:
            raise ValueError(f"NaN score {key} #{idx}")
        seen.add((key, idx))
    return rows


def select(rows, global_top=None, thresh=None, per_image_max=None):
    if (global_top is None) == (thresh is None):
        raise ValueError("exactly one of global_top / thresh is required")
    ordered = sorted(rows, key=lambda r: (-r[2], r[0], r[1]))
    if global_top is not None and per_image_max is None:
        return [(k, i) for k, i, _ in ordered[:global_top]]
    kept, per = [], Counter()
    for k, i, s in ordered:
        if global_top is not None and len(kept) >= global_top:
            break  # global_top + per_image_max: walk the ranking, skip full images, stop at N
        if thresh is not None and s < thresh:
            break
        if per_image_max is not None and per[k] >= per_image_max:
            continue
        per[k] += 1
        kept.append((k, i))
    return kept


def apply(base, selected):
    out = copy.deepcopy(base)
    for key, idx in selected:
        if not key.startswith("test/IR/"):
            raise ValueError(f"{key}: not an IR key")
        if key not in base or not (0 <= idx < len(base[key])):
            raise ValueError(f"{key} #{idx}: no such object")
        if base[key][idx].get("label") != "solar_panel":
            raise ValueError(f"{key} #{idx}: base label is {base[key][idx].get('label')!r}, not solar_panel")
        out[key][idx]["label"] = "hotspot"
        out[key][idx]["reason"] = REASON
    return out


def verify(base, out, selected):
    sel = set(selected)
    if len(sel) != len(selected):
        raise ValueError("selection has duplicates")
    if list(base) != list(out):
        raise ValueError("key set/order changed")
    changed = 0
    for key in base:
        if len(base[key]) != len(out[key]):
            raise ValueError(f"{key}: object count changed")
        for i, (b, o) in enumerate(zip(base[key], out[key])):
            if (key, i) in sel:
                if b["label"] != "solar_panel" or o["label"] != "hotspot" or o.get("reason") != REASON:
                    raise ValueError(f"{key} #{i}: wrong relabel")
                strip = lambda d: {k: v for k, v in d.items() if k not in ("label", "reason")}
                if strip(b) != strip(o) or b["points"] != o["points"]:
                    raise ValueError(f"{key} #{i}: fields other than label/reason changed")
                changed += 1
            elif json.dumps(b, ensure_ascii=False, sort_keys=True) != json.dumps(o, ensure_ascii=False, sort_keys=True):
                raise ValueError(f"{key} #{i}: unselected object changed")
    if changed != len(sel):
        raise ValueError("changed count != selection")
    return changed


def color_map(range_csv, keys):
    cmap = {}
    if range_csv and Path(range_csv).exists():
        with open(range_csv, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                cmap[r["key"]] = r["color"].strip().lower() == "true"
    missing = [k for k in keys if k not in cmap]
    if missing:  # fallback: src.ir_normalize on the image itself
        import cv2
        from common import ir_normalize
        for k in missing:
            img = cv2.imread(str(ROOT / "data" / k))
            if img is None:
                raise FileNotFoundError(f"cannot decide pseudo-color for {k}")
            cmap[k] = bool(ir_normalize.is_color(img))
    return cmap


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=str(ROOT / "work/chain/sub03_hs_C.json"))
    ap.add_argument("--scores", required=True)
    ap.add_argument("--score-col", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--global-top", type=int)
    g.add_argument("--thresh", type=float)
    ap.add_argument("--per-image-max", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-range", default=str(DEFAULT_RANGE))
    ap.add_argument("--test-images", default=str(TEST_LIST))
    args = ap.parse_args(argv)
    out_path = Path(args.out).resolve()
    if out_path.exists():
        sys.exit(f"refusing to overwrite {out_path}")

    with open(args.base, encoding="utf-8") as f:
        base = json.load(f)
    rows = read_scores(args.scores, args.score_col)
    selected = select(rows, args.global_top, args.thresh, args.per_image_max)
    out = apply(base, selected)
    n = verify(base, out, selected)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    test_ids = make_submission.load_test_list(args.test_images)
    errs = make_submission.check(str(out_path), test_ids)
    if errs:
        print("make_submission check FAILED:", *errs, sep="\n  - ")
        sys.exit(1)
    # re-read written file and verify again (catches serialization problems)
    with open(out_path, encoding="utf-8") as f:
        verify(base, json.load(f), selected)
    print(f"make_submission check OK ({len(out)} keys)")

    per_img = Counter(k for k, _ in selected)
    cmap = color_map(args.image_range, per_img)
    n_color = sum(v for k, v in per_img.items() if cmap[k])
    manifest = {
        "status": "local_candidate_not_uploaded",
        "params": {"base": args.base, "scores": args.scores, "score_col": args.score_col,
                   "global_top": args.global_top, "thresh": args.thresh,
                   "per_image_max": args.per_image_max, "out": args.out, "reason": REASON},
        "base_sha256": sha256(args.base), "scores_sha256": sha256(args.scores),
        "output_sha256": sha256(out_path), "output_bytes": out_path.stat().st_size,
        "relabeled_total": n, "relabeled_pseudocolor": n_color, "relabeled_grayscale": n - n_color,
        "images_touched": len(per_img),
        "per_image_count_distribution": dict(sorted(Counter(per_img.values()).items())),
        "per_image_counts": dict(sorted(per_img.items())),
        "check": "make_submission.check passed; base-vs-out diff verified (only label+reason of selected objects)",
    }
    mpath = Path(str(out_path) + ".manifest.json")
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("relabeled_total", "relabeled_pseudocolor",
                                                "relabeled_grayscale", "images_touched", "output_sha256")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
