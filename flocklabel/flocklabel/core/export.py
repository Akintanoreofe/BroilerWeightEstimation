"""Export labelled frames into a dataset *pool* that grows in batches.

An export folder is a pool: the first export into an empty folder creates it,
and later exports, from any project, folder or day range, add to it. Every
video appears once, keyed by its file name. Exporting a video again replaces
its entry only if its labels changed, and a video that is now skipped or has
no labelled frames is taken out (only if this project put it there). The
pool's ``flocklabel_pool.json`` remembers what is in it; the manifest files
are rebuilt from it after every batch.

* :func:`export_dataset` writes images, YOLO labels, ``annotations_coco.json``
  (``weight_g`` per box), ``manifest.csv`` and ``sequences/``. Each video's
  train/val/test split is fixed by its name, so new batches never reshuffle it.
* :func:`export_evaluation` writes the layout BroilerWeightEstimation reads:
  one trimmed (optionally cropped) clip per video in ``test_videos/`` with
  ``metadata.csv`` (median reading, kg), plus per-frame ground truth for
  ``evaluate_against_gt.py``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import cv2

from flocklabel import __version__
from .db import Project
from .video import iter_frames

POOL_FILE = "flocklabel_pool.json"
MIN_BOX_SIDE_PX = 277 // 3      # BroilerWeightEstimation drops smaller contours (template 277 px / 3)
EDGE_MARGIN_PX = 10             # ...and contours touching the frame border
Progress = Optional[Callable[[int, int, str], bool]]


# ----------------------------------------------------------------- helpers
def video_key(rel_path: str) -> str:
    """Pool key of a video: its file name (NVR names carry date, time and a serial number)."""
    return Path(rel_path).name


def _safe_stem(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(key).stem)[:120]


def stable_split(key: str, ratios=(0.7, 0.15, 0.15), seed: int = 42) -> str:
    """train / val / test from a hash of the video name: the same video always lands in the same split."""
    h = int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12
    total = sum(ratios) or 1.0
    return "train" if h < ratios[0] / total else "val" if h < (ratios[0] + ratios[1]) / total else "test"


def _even_sample(frames: list[int], k: Optional[int]) -> list[int]:
    if not k or len(frames) <= k:
        return frames
    if k == 1:
        return [frames[len(frames) // 2]]
    step = (len(frames) - 1) / (k - 1)
    return sorted({frames[round(i * step)] for i in range(k)})


def _fingerprint(rows: list[dict], extra) -> str:
    data = [(r["frame_idx"], round(r["x1"], 1), round(r["y1"], 1), round(r["x2"], 1), round(r["y2"], 1),
             r["weight_g"]) for r in rows]
    return hashlib.md5(json.dumps([data, extra], default=str).encode()).hexdigest()


def _nothing() -> ValueError:
    return ValueError("Nothing to export: no frames with both a box and a scale reading in the chosen "
                      "folder and dates (videos marked 'skip' are left out).")


class Pool:
    """The ``flocklabel_pool.json`` of an export folder."""

    def __init__(self, folder: Path, kind: str):
        self.folder = Path(folder)
        self.path = self.folder / POOL_FILE
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if self.data.get("kind") != kind:
                raise ValueError(f"{self.folder} is a {self.data.get('kind')} pool; choose another folder "
                                 f"for the {kind} export.")
            self.is_new = False
        else:
            if self.folder.exists() and any(p.name != ".DS_Store" for p in self.folder.iterdir()):
                raise ValueError(f"{self.folder} already has files but is not a FlockLabel pool. "
                                 "Choose an empty folder to start a new pool, or an existing pool to add to.")
            self.data = {"kind": kind, "created": datetime.now().isoformat(timespec="seconds"),
                         "videos": {}, "batches": [], "next_id": 1}
            self.is_new = True
        self.folder.mkdir(parents=True, exist_ok=True)

    @property
    def videos(self) -> dict:
        return self.data["videos"]

    def save(self) -> None:
        self.data["updated"] = datetime.now().isoformat(timespec="seconds")
        self.data["app_version"] = __version__
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)

    def remove_files(self, key: str) -> None:
        for rel in self.videos.get(key, {}).get("files", []):
            (self.folder / rel).unlink(missing_ok=True)


def describe_pool(folder: Path | str) -> Optional[dict]:
    """Summary of an existing pool (kind, videos, frames, settings) or ``None``."""
    path = Path(folder) / POOL_FILE
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    vids = d.get("videos", {})
    return {"kind": d.get("kind"), "videos": len(vids),
            "frames": sum(len(v.get("frames", v.get("gt", []))) for v in vids.values()),
            "batches": len(d.get("batches", [])), "ratios": d.get("ratios"), "seed": d.get("seed"),
            "updated": d.get("updated")}


def _plan(project: Project, pool: Pool, rows: list[dict], scope: dict, extra) -> tuple[dict, list[str]]:
    """Group rows by video and decide what to (re)write; find this project's videos to take out."""
    by_key: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_key[video_key(r["rel_path"])].append(r)
    for key, rs in by_key.items():
        if len({r["clip_id"] for r in rs}) > 1:
            paths = sorted({str(r["path"]) for r in rs})
            raise ValueError(f"Two videos share the file name {key}:\n" + "\n".join(paths) +
                             "\nRename one of them, or export the folders separately into different pools.")
    # videos of this project in the chosen folder/dates that are now skipped or unlabelled
    sql = ("SELECT c.rel_path, c.status, (SELECT COUNT(*) FROM labels l WHERE l.clip_id=c.id AND "
           "l.weight_g IS NOT NULL) AS n FROM clips c WHERE 1=1")
    args: list = []
    if scope.get("source_id") is not None:
        sql += " AND c.source_id=?"
        args.append(scope["source_id"])
    if scope.get("date_from"):
        sql += " AND substr(c.start_local,1,10) >= ?"
        args.append(scope["date_from"])
    if scope.get("date_to"):
        sql += " AND substr(c.start_local,1,10) <= ?"
        args.append(scope["date_to"])
    me = str(project.folder.resolve())
    stale = [video_key(r["rel_path"]) for r in project.conn.execute(sql, args)
             if (r["status"] == "skip" or r["n"] == 0) and video_key(r["rel_path"]) in pool.videos
             and pool.videos[video_key(r["rel_path"])].get("project") == me]
    plan = {}
    for key, rs in by_key.items():
        fp = _fingerprint(rs, extra)
        old = pool.videos.get(key)
        intact = old is not None and all((pool.folder / f).is_file() for f in old.get("files", []))
        plan[key] = {"rows": sorted(rs, key=lambda r: r["frame_idx"]), "fingerprint": fp,
                     "action": "add" if old is None else
                     ("same" if old.get("fingerprint") == fp and intact else "update")}
    return plan, stale


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _summary(plan: dict, stale: list[str]) -> dict:
    acts = [p["action"] for p in plan.values()]
    return {"added": acts.count("add"), "updated": acts.count("update"), "unchanged": acts.count("same"),
            "removed": len(stale)}


# ----------------------------------------------------------------- dataset
def export_dataset(project: Project, out_dir: Path | str, *, only_done: bool = False,
                   date_from: Optional[str] = None, date_to: Optional[str] = None,
                   source_id: Optional[int] = None, ratios=(0.7, 0.15, 0.15), seed: int = 42,
                   max_frames_per_video: Optional[int] = None, jpeg_quality: int = 95,
                   write_crops: bool = False, progress: Progress = None) -> dict:
    """Add the chosen labelled videos to a dataset pool (a new one if ``out_dir`` is empty)."""
    out = Path(out_dir)
    pool = Pool(out, "dataset")
    if pool.is_new:
        pool.data.update(ratios=list(ratios), seed=seed, max_frames_per_video=max_frames_per_video,
                         write_crops=write_crops)
    ratios, seed = tuple(pool.data["ratios"]), pool.data["seed"]
    max_frames_per_video, write_crops = pool.data["max_frames_per_video"], pool.data["write_crops"]
    rows = project.export_rows(only_done=only_done, date_from=date_from, date_to=date_to, source_id=source_id)
    plan, stale = _plan(project, pool, rows, {"source_id": source_id, "date_from": date_from, "date_to": date_to},
                        [max_frames_per_video, write_crops])
    if not plan and not stale:
        raise _nothing()

    todo = [k for k, p in plan.items() if p["action"] != "same"]
    total = sum(len(_even_sample([r["frame_idx"] for r in plan[k]["rows"]], max_frames_per_video)) for k in todo)
    done = 0
    for key in stale:
        pool.remove_files(key)
        del pool.videos[key]
    failed: list[str] = []
    for key in todo:
        rs = plan[key]["rows"]
        keep = set(_even_sample([r["frame_idx"] for r in rs], max_frames_per_video))
        wanted = {r["frame_idx"]: r for r in rs if r["frame_idx"] in keep}
        sp = stable_split(key, ratios, seed)
        stem0 = _safe_stem(key)
        pool.remove_files(key)
        pool.videos.pop(key, None)
        frames, files = [], []
        try:
            if not Path(rs[0]["path"]).is_file():
                raise ValueError(f"source video not found: {rs[0]['path']}")
            decoded = iter_frames(rs[0]["path"], last=max(wanted))
            for f, bgr, _ in decoded:
                if f not in wanted:
                    continue
                r = wanted[f]
                done += 1
                if progress and progress(done, total, key) is False:
                    for rel in files:                       # drop this video's half-written frames
                        (out / rel).unlink(missing_ok=True)
                    pool.videos.pop(key, None)
                    pool.save()
                    _rebuild_dataset(pool)
                    raise InterruptedError("Export stopped. Videos finished before stopping are in the pool.")
                H, W = bgr.shape[:2]
                stem = f"{stem0}_f{f:05d}"
                img, lab = f"images/{sp}/{stem}.jpg", f"labels/{sp}/{stem}.txt"
                (out / img).parent.mkdir(parents=True, exist_ok=True)
                (out / lab).parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(out / img), bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
                    continue                        # never list a frame whose image was not saved
                x1, y1 = max(0.0, r["x1"]), max(0.0, r["y1"])
                x2, y2 = min(float(W), r["x2"]), min(float(H), r["y2"])
                (out / lab).write_text(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                                       f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
                files += [img, lab]
                if write_crops:
                    crop = f"crops/{sp}/{stem}.jpg"
                    (out / crop).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out / crop), bgr[int(y1):int(y2), int(x1):int(x2)], [cv2.IMWRITE_JPEG_QUALITY,
                                                                                        jpeg_quality])
                    files.append(crop)
                frames.append({"frame_idx": f, "image": img, "label": lab, "img_w": W, "img_h": H,
                               "timestamp_local": r["timestamp"].isoformat(timespec="milliseconds"),
                               "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                               "weight_g": r["weight_g"]})
        except (ValueError, OSError, cv2.error) as err:
            for rel in files:
                (out / rel).unlink(missing_ok=True)
            failed.append(f"{key}: {err}")
            continue
        if not frames:
            for rel in files:
                (out / rel).unlink(missing_ok=True)
            failed.append(f"{key}: none of its labelled frames could be decoded (the file may be damaged)")
            continue
        if len(frames) < len(wanted):
            failed.append(f"{key}: only {len(frames)} of {len(wanted)} labelled frames could be read; "
                          "the rest were left out")
        seq = f"sequences/{_safe_stem(key)}.json"
        files.append(seq)
        pool.videos[key] = {"split": sp, "fingerprint": plan[key]["fingerprint"], "frames": frames,
                            "files": files, "median_weight_g": statistics.median(x["weight_g"] for x in frames),
                            "source": str(rs[0]["path"]), "project": str(project.folder.resolve()),
                            "start_local": rs[0]["start_local"],
                            "exported": datetime.now().isoformat(timespec="seconds")}
    counts = _summary(plan, stale)
    counts["added"] -= sum(1 for k in todo if plan[k]["action"] == "add" and k not in pool.videos)
    counts["updated"] -= sum(1 for k in todo if plan[k]["action"] == "update" and k not in pool.videos)
    pool.data["batches"].append({"time": datetime.now().isoformat(timespec="seconds"),
                                 "project": str(project.folder.resolve()), **counts, "failed": failed,
                                 "filters": {"source_id": source_id, "only_done": only_done,
                                             "date_from": date_from, "date_to": date_to}})
    pool.save()
    totals = _rebuild_dataset(pool)
    project.log_export("dataset", out, json.dumps(counts), totals["images"], totals["images"])
    return {**counts, **totals, "failed": failed + totals.pop("dropped"), "new_pool": pool.is_new}


def _rebuild_dataset(pool: Pool) -> dict:
    out = pool.folder
    coco = {"info": {"description": "FlockLabel dataset pool", "version": __version__,
                     "date_created": datetime.now().isoformat(timespec="seconds")},
            "categories": [{"id": 1, "name": "chicken"}], "images": [], "annotations": []}
    manifest, dropped = [], []
    (out / "sequences").mkdir(exist_ok=True)
    for key in sorted(pool.videos):
        v = pool.videos[key]
        present = [fr for fr in v["frames"] if (out / fr["image"]).is_file()]   # never list a missing image
        if len(present) < len(v["frames"]):
            dropped.append(f"{key}: {len(v['frames']) - len(present)} image(s) missing from the pool folder; "
                           "left out of the manifest (add the video again to rebuild them)")
        for fr in present:
            i = len(coco["images"]) + 1
            x1, y1, x2, y2 = fr["bbox_xyxy"]
            coco["images"].append({"id": i, "file_name": fr["image"], "width": fr["img_w"], "height": fr["img_h"],
                                   "video": key, "frame_idx": fr["frame_idx"],
                                   "timestamp_local": fr["timestamp_local"]})
            coco["annotations"].append({"id": i, "image_id": i, "category_id": 1,
                                        "bbox": [x1, y1, round(x2 - x1, 1), round(y2 - y1, 1)],
                                        "area": round((x2 - x1) * (y2 - y1), 1), "iscrowd": 0,
                                        "attributes": {"weight_g": fr["weight_g"], "video": key,
                                                       "video_median_weight_g": v["median_weight_g"]}})
            manifest.append([fr["image"], v["split"], key, fr["timestamp_local"], fr["frame_idx"],
                             round(x1), round(y1), round(x2), round(y2), fr["img_w"], fr["img_h"],
                             fr["weight_g"], v["median_weight_g"]])
        (out / f"sequences/{_safe_stem(key)}.json").write_text(json.dumps(
            {"video": key, "split": v["split"], "median_weight_g": v["median_weight_g"], "source": v["source"],
             "frames": v["frames"]}, indent=1))
    _write_csv(out / "manifest.csv", ["image_path", "split", "video", "timestamp_local", "frame_idx", "x1", "y1",
                                      "x2", "y2", "img_w", "img_h", "weight_g", "video_median_weight_g"], manifest)
    (out / "annotations_coco.json").write_text(json.dumps(coco, indent=1))
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                                   "test: images/test\nnames:\n  0: chicken\n")
    splits = {s: sum(v["split"] == s for v in pool.videos.values()) for s in ("train", "val", "test")}
    return {"videos": len(pool.videos), "images": len(coco["images"]), "splits": splits, "dropped": dropped}


# -------------------------------------------------------------- evaluation
def export_evaluation(project: Project, out_dir: Path | str, *, only_done: bool = False,
                      date_from: Optional[str] = None, date_to: Optional[str] = None,
                      source_id: Optional[int] = None, progress: Progress = None) -> dict:
    """Add the chosen labelled videos to an evaluation pool (a new one if ``out_dir`` is empty)."""
    out = Path(out_dir)
    pool = Pool(out, "evaluation")
    crop = project.crop
    rows = project.export_rows(only_done=only_done, date_from=date_from, date_to=date_to, source_id=source_id)
    plan, stale = _plan(project, pool, rows, {"source_id": source_id, "date_from": date_from, "date_to": date_to},
                        [crop, project.pixel_to_cm])
    if not plan and not stale:
        raise _nothing()
    for key in stale:
        pool.remove_files(key)
        del pool.videos[key]
    todo = [k for k, p in plan.items() if p["action"] != "same"]
    warnings: list[str] = []
    failed: list[str] = []
    for i, key in enumerate(todo):
        if progress and progress(i, len(todo), key) is False:
            pool.save()
            _rebuild_evaluation(pool)
            raise InterruptedError("Export stopped. Videos finished before stopping are in the pool.")
        rs = plan[key]["rows"]
        first = rs[0]
        frames = {r["frame_idx"]: r for r in rs}
        f0, f1 = min(frames), max(frames)
        old = pool.videos.get(key)
        pid = old["pool_id"] if old else pool.data["next_id"]
        pool.remove_files(key)
        pool.videos.pop(key, None)
        ts = frames[f0]["timestamp"]
        name = f"v{pid:05d}_{ts:%Y%m%d_%H%M%S}.mp4"
        (out / "test_videos").mkdir(parents=True, exist_ok=True)
        clip_file = out / "test_videos" / name
        try:
            box, note = _write_clip(first["path"], clip_file, f0, f1, first["fps"], crop)
        except (ValueError, OSError, cv2.error) as err:
            clip_file.unlink(missing_ok=True)
            failed.append(f"{key}: {err}")
            continue
        if not old:
            pool.data["next_id"] += 1
        cx, cy, cw, ch = box
        gt, warn = [], ([f"{key}: {note}"] if note else [])
        for f, r in sorted(frames.items()):
            x1, y1 = max(r["x1"] - cx, 0), max(r["y1"] - cy, 0)
            x2, y2 = min(r["x2"] - cx, cw), min(r["y2"] - cy, ch)
            tag = f"{key} frame {f + 1}"
            if x2 <= x1 or y2 <= y1:
                warn.append(f"{tag}: box is outside the evaluation crop")
                continue
            if min(x1, y1) <= EDGE_MARGIN_PX or x2 >= cw - EDGE_MARGIN_PX or y2 >= ch - EDGE_MARGIN_PX:
                warn.append(f"{tag}: box touches the crop edge; the pipeline drops such birds")
            if x2 - x1 < MIN_BOX_SIDE_PX or y2 - y1 < MIN_BOX_SIDE_PX:
                warn.append(f"{tag}: box {x2 - x1:.0f}x{y2 - y1:.0f}px is under the pipeline's "
                            f"{MIN_BOX_SIDE_PX}px minimum")
            gt.append([f - f0 + 1, round(x1), round(y1), round(x2 - x1), round(y2 - y1),
                       round(r["weight_g"] / 1000, 4)])
        weights = [r["weight_g"] for r in rs]
        warnings += warn
        pool.videos[key] = {"pool_id": pid, "clip_name": name, "fingerprint": plan[key]["fingerprint"],
                            "files": [f"test_videos/{name}"], "gt": gt, "warnings": warn,
                            "weight_kg": round(statistics.median(weights) / 1000, 4),
                            "min_weight_kg": round(min(weights) / 1000, 4),
                            "max_weight_kg": round(max(weights) / 1000, 4), "n_frames": f1 - f0 + 1,
                            "start_local": ts.isoformat(timespec="seconds"), "first_frame": f0,
                            "pixel_to_cm": project.pixel_to_cm, "crop": list(box), "source": str(first["path"]),
                            "project": str(project.folder.resolve()),
                            "exported": datetime.now().isoformat(timespec="seconds")}
    counts = _summary(plan, stale)
    counts["added"] -= sum(1 for k in todo if plan[k]["action"] == "add" and k not in pool.videos)
    counts["updated"] -= sum(1 for k in todo if plan[k]["action"] == "update" and k not in pool.videos)
    pool.data["batches"].append({"time": datetime.now().isoformat(timespec="seconds"),
                                 "project": str(project.folder.resolve()), **counts, "failed": failed,
                                 "filters": {"source_id": source_id, "only_done": only_done,
                                             "date_from": date_from, "date_to": date_to}})
    pool.save()
    totals = _rebuild_evaluation(pool)
    project.log_export("evaluation", out, json.dumps(counts), totals["videos"], totals["boxes"])
    return {**counts, **totals, "warnings": warnings, "failed": failed + totals.pop("dropped"),
            "new_pool": pool.is_new}


def _write_clip(src: Path, dst: Path, f0: int, f1: int, fps: float,
                crop: Optional[tuple]) -> tuple[tuple[int, int, int, int], str]:
    """Write frames f0..f1 of ``src`` (cropped) to ``dst`` and check the result.

    Returns the crop actually used and a note. Raises ``ValueError`` if the clip
    could not be written completely, so the video is never listed without its file.
    """
    if not Path(src).is_file():
        raise ValueError(f"source video not found: {src}")
    writer, box, note, n = None, None, "", 0
    try:
        for f, bgr, _ in iter_frames(src, last=f1):
            if f < f0:
                continue
            if writer is None:
                H, W = bgr.shape[:2]
                box = (0, 0, W, H)
                if crop:
                    cx, cy, cw, ch = (int(v) for v in crop)
                    cx, cy = max(0, cx), max(0, cy)
                    cw, ch = min(cw, W - cx), min(ch, H - cy)
                    if cw >= 32 and ch >= 32:
                        box = (cx, cy, cw - cw % 2, ch - ch % 2)     # even sizes: some codecs refuse odd ones
                    else:
                        note = (f"evaluation crop {crop} does not fit this {W}x{H} video; "
                                "the full frame was used")
                writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps or 10.0,
                                         (box[2], box[3]))
                if not writer.isOpened():
                    raise ValueError(f"could not create the clip ({box[2]}x{box[3]}) with the mp4v codec")
            x, y, w, h = box
            writer.write(bgr[y:y + h, x:x + w])
            n += 1
    finally:
        if writer is not None:
            writer.release()
    expected = f1 - f0 + 1
    if n == 0:
        raise ValueError(f"no frame could be decoded between frames {f0 + 1} and {f1 + 1} "
                         "(the file may be damaged or shorter than when it was labelled)")
    if n < expected:
        dst.unlink(missing_ok=True)
        raise ValueError(f"only {n} of {expected} frames could be decoded (frames {f0 + 1}-{f1 + 1}); "
                         "the file may be damaged")
    if not dst.is_file() or dst.stat().st_size == 0:
        raise ValueError("the clip file was not written")
    return box, note


def _rebuild_evaluation(pool: Pool) -> dict:
    out = pool.folder
    (out / "test_videos").mkdir(exist_ok=True)
    (out / "ground_truth").mkdir(exist_ok=True)
    meta, gt, events, dropped = [], [], [], []
    for key in sorted(pool.videos, key=lambda k: pool.videos[k]["pool_id"]):
        v = pool.videos[key]
        if not (out / "test_videos" / v["clip_name"]).is_file():      # never list a clip that is not there
            dropped.append(f"{key}: clip {v['clip_name']} is missing from test_videos; left out of metadata.csv "
                           "(add the video to the pool again to rebuild it)")
            continue
        meta.append([v["clip_name"], v["weight_kg"]])
        gt += [[v["clip_name"], *g[:5], g[5], v["pool_id"], "", ""] for g in v["gt"]]
        events.append([v["pool_id"], v["clip_name"], v["weight_kg"], v["min_weight_kg"], v["max_weight_kg"],
                       v["n_frames"], v["start_local"], v["pixel_to_cm"] or "", v["source"], v["first_frame"], key])
    _write_csv(out / "test_videos" / "metadata.csv", ["video_name", "weight_kg"], meta)
    _write_csv(out / "ground_truth" / "gt_boxes.csv",
               ["video_name", "frame_idx", "x", "y", "w", "h", "weight_kg", "event_id", "bird_id", "flags"], gt)
    _write_csv(out / "ground_truth" / "events.csv",
               ["event_id", "video_name", "weight_kg", "min_weight_kg", "max_weight_kg", "n_frames", "start_local",
                "pixel_to_cm", "source_video", "source_first_frame", "original_name"], events)
    (out / "README.txt").write_text(
        "Evaluation pool for BroilerWeightEstimation (made by FlockLabel)\n\n"
        "After adding a batch, re-run the pipeline on the whole pool. From the repo's src/ folder:\n"
        f"  python run_eval.py \"{out.resolve()}\"\n"
        f"  python evaluate_against_gt.py \"{(out / 'ground_truth' / 'gt_boxes.csv').resolve()}\" "
        f"--results-dir \"{(out / 'results').resolve()}\"\n")
    return {"videos": len(meta), "boxes": len(gt), "dropped": dropped}
