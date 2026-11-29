"""Tests for the Qt-free core: file-name dates, import, labels and both exporters.

Run from the flocklabel folder:  python -m pytest -q
Demo footage is generated once into a temporary folder. Set FLOCKLABEL_REAL_VIDEO
to one of your own videos to also run the real-file test.
"""

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flocklabel.core.db import Project  # noqa: E402
from flocklabel.core.export import (POOL_FILE, describe_pool, export_dataset, export_evaluation,  # noqa: E402
                                     stable_split)
from flocklabel.core.parser import parse_name  # noqa: E402
from flocklabel.core.video import iter_frames, probe, scan_folder  # noqa: E402

REAL = os.environ.get("FLOCKLABEL_REAL_VIDEO")


@pytest.fixture(scope="session")
def demo_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo_videos")
    subprocess.run([sys.executable, str(ROOT / "tools" / "make_demo_data.py"), str(out)],
                   check=True, capture_output=True)
    return out


@pytest.fixture()
def project(tmp_path, demo_dir):
    p = Project(tmp_path / "proj")
    rep = scan_folder(p, demo_dir)
    assert rep.added == 13 and rep.no_date_in_name == ["misc_export_0001.mp4"]
    yield p
    p.close()


@pytest.fixture()
def two_folders(tmp_path, demo_dir):
    """Demo videos split into two folders: 14-15 Oct and 16 Oct (+ the undated file)."""
    a, b = tmp_path / "batch_a", tmp_path / "batch_b"
    a.mkdir()
    b.mkdir()
    for f in demo_dir.glob("*.mp4"):
        shutil.copy(f, (a if f.name.startswith(("2025-10-14", "2025-10-15")) else b) / f.name)
    return a, b


def bird_box(size):
    cx, cy = 610, 495
    return {"x1": cx - 95 * size, "y1": cy - 62 * size, "x2": cx + 0.95 * 95 * size + 26 * size, "y2": cy + 62 * size}


def label_demo(project, demo_dir, n=6):
    """Label n frames per imported demo video with the box and the reading shown on screen."""
    truth = json.loads((demo_dir / "demo_ground_truth.json").read_text())["clips"]
    for t in truth:
        row = project.conn.execute("SELECT id FROM clips WHERE rel_path=?", (t["file"],)).fetchone()
        if row is None:
            continue
        cid = row["id"]
        on, _ = t["bird_on_scale_frames"]
        size = 0.85 + (t["weight_g"] - 1800) / 1400 * 0.35
        for k, f in enumerate(range(on, on + n)):
            # readings wobble by a few grams frame to frame, as a real scale does
            project.set_label(cid, f, dict(bird_box(size), weight_g=t["weight_g"] + (k % 3) - 1, time_ms=f * 100.0))
    return truth


# ------------------------------------------------------------------ parsing
@pytest.mark.parametrize("name, start, end", [
    ("2025-10-01_16-59-45_to_16-59-47__ch00__SWF_1000381605376.mp4", "2025-10-01 16:59:45", "2025-10-01 16:59:47"),
    ("00d5b8aa-2025-10-01_16-59-45_to_16-59-47__ch00__SWF_1000381605376.mp4", "2025-10-01 16:59:45", "2025-10-01 16:59:47"),
    ("2025-10-01_23-59-58_to_00-00-03__ch00.mp4", "2025-10-01 23:59:58", "2025-10-02 00:00:03"),
    ("ch01_20251014073000_20251014080000.mp4", "2025-10-14 07:30:00", "2025-10-14 08:00:00"),
    ("NVR 2025-10-14 07.30.00.mp4", "2025-10-14 07:30:00", None),
])
def test_dates_from_names(name, start, end):
    p = parse_name(name)
    assert str(p.start) == start
    assert (str(p.end) if p.end else None) == end


def test_names_without_dates():
    assert parse_name("video.mp4") is None
    assert parse_name("2025-13-45_99-99-99.mp4") is None      # impossible date is not mis-read
    assert parse_name("cam-20251014073000.mp4", r"cam-(?P<start>\d{14})").start.hour == 7


# ------------------------------------------------------------- import/labels
def test_import_and_calendar(project):
    days = project.days_with_footage()
    assert {"2025-10-14", "2025-10-15", "2025-10-16"} <= set(days)
    clips = project.clips(day="2025-10-14")
    assert len(clips) == 4
    assert clips[0]["start_local"] == "2025-10-14T07:40:45" and clips[0]["end_local"] == "2025-10-14T07:40:51"
    assert clips[0]["n_frames"] == 60 and clips[0]["width"] == 1280


def test_labels_one_per_frame_and_status(project, demo_dir):
    label_demo(project, demo_dir)
    cid = project.clips(day="2025-10-14")[0]["id"]
    labs = project.labels(cid)
    assert len(labs) == 6
    f = min(labs)
    project.set_label(cid, f, dict(labs[f], x1=10, x2=5))          # replace, and coords get ordered
    assert project.label(cid, f)["x1"] == 5 and len(project.labels(cid)) == 6
    project.set_label(cid, f, None)
    assert len(project.labels(cid)) == 5
    assert project.days_with_footage()["2025-10-14"] == "some"
    for c in project.clips(day="2025-10-14"):
        project.set_clip_status(c["id"], "done")
    assert project.days_with_footage()["2025-10-14"] == "done"


def test_unweighed_and_skipped_are_not_exported(project, demo_dir, tmp_path):
    label_demo(project, demo_dir)
    cid = project.clips(day="2025-10-14")[0]["id"]
    f = min(project.labels(cid))
    project.set_label(cid, f, dict(project.label(cid, f), weight_g=None))
    rows = project.export_rows()
    assert len(rows) == 12 * 6 - 1
    project.set_clip_status(cid, "skip")
    assert len(project.export_rows()) == 11 * 6
    assert len(project.export_rows(only_done=True)) == 0
    assert {r["start_local"][:10] for r in project.export_rows(date_from="2025-10-16")} == {"2025-10-16"}


def test_split_is_stable_per_video():
    names = [f"2025-10-{d:02d}_10-00-00_to_10-00-05__ch00__SWF_{d}.mp4" for d in range(1, 61)]
    splits = [stable_split(n) for n in names]
    assert splits == [stable_split(n) for n in names]                 # same name, same split, every time
    assert 0.5 < splits.count("train") / 60 < 0.9 and {"val", "test"} <= set(splits)
    assert stable_split(names[0], seed=1) in ("train", "val", "test")


# ------------------------------------------------------------ many folders
def test_two_folders_in_one_project(tmp_path, two_folders, demo_dir):
    a, b = two_folders
    p = Project(tmp_path / "proj")
    ra, rb = scan_folder(p, a), scan_folder(p, b)
    assert (ra.added, rb.added) == (8, 5) and ra.source_id != rb.source_id
    assert scan_folder(p, a).added == 0                                  # re-import only adds new files
    srcs = {s["name"]: s for s in p.sources()}
    assert srcs["batch_a"]["n_clips"] == 8 and srcs["batch_b"]["n_clips"] == 5
    for c in p.clips():
        assert p.clip_path(c).exists()                                   # each video found in its own folder
    assert len(p.clips(source_id=ra.source_id)) == 8
    assert set(p.days_with_footage(source_id=rb.source_id)) >= {"2025-10-16"}
    moved = tmp_path / "moved_b"
    shutil.move(str(b), moved)
    p.relink_source(rb.source_id, moved)
    assert all(p.clip_path(c).exists() for c in p.clips(source_id=rb.source_id))
    label_demo(p, demo_dir)
    p.remove_source(ra.source_id)
    assert len(p.clips()) == 5 and p.conn.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == 4 * 6
    p.close()


def test_upgrade_of_single_folder_project(tmp_path, demo_dir):
    """A project made by the previous version (no folders table) keeps its videos and labels."""
    import sqlite3
    proj = tmp_path / "old"
    proj.mkdir()
    con = sqlite3.connect(proj / "flocklabel.sqlite")
    con.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE clips (id INTEGER PRIMARY KEY, rel_path TEXT NOT NULL UNIQUE, start_local TEXT NOT NULL,
            end_local TEXT NOT NULL, fps REAL NOT NULL, n_frames INTEGER NOT NULL, width INTEGER NOT NULL,
            height INTEGER NOT NULL, time_source TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'todo',
            readable INTEGER NOT NULL DEFAULT 1);
        CREATE INDEX idx_clips_time ON clips(start_local);
        CREATE TABLE labels (id INTEGER PRIMARY KEY, clip_id INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
            frame_idx INTEGER NOT NULL, time_ms REAL, x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL,
            y2 REAL NOT NULL, weight_g REAL, updated_at TEXT NOT NULL DEFAULT (datetime('now')),
            UNIQUE (clip_id, frame_idx));
    """)
    name = "2025-10-14_07-40-45_to_07-40-51__ch00__SWF_1000000000001.mp4"
    con.execute("INSERT INTO meta VALUES ('schema_version','2'), ('video_root', ?)", (str(demo_dir),))
    con.execute("INSERT INTO clips VALUES (7, ?, '2025-10-14T07:40:45', '2025-10-14T07:40:51', 10, 60, 1280, 720, "
                "'filename', 'done', 1)", (name,))
    con.execute("INSERT INTO labels(clip_id, frame_idx, x1, y1, x2, y2, weight_g) VALUES (7, 20, 1, 2, 300, 400, 2412)")
    con.commit()
    con.close()
    p = Project(proj)
    c = p.clips()[0]
    assert c["id"] == 7 and c["status"] == "done" and p.clip_path(c) == demo_dir.resolve() / name
    assert p.labels(7)[20]["weight_g"] == 2412
    assert p.conn.execute("PRAGMA foreign_key_check").fetchall() == []
    p.set_label(7, 21, {"x1": 1, "y1": 2, "x2": 300, "y2": 400, "weight_g": 2410})   # still writable
    p.conn.execute("DELETE FROM clips WHERE id=7")
    p.conn.commit()
    assert p.conn.execute("SELECT COUNT(*) FROM labels").fetchone()[0] == 0          # cascade still works
    p.close()
    assert Project(proj).get_meta("schema_version") == "3"


# ----------------------------------------------------------- batch pools
def test_dataset_pool_grows_in_batches(tmp_path, two_folders, demo_dir):
    a, b = two_folders
    p = Project(tmp_path / "proj")
    sa, sb = scan_folder(p, a).source_id, scan_folder(p, b).source_id
    label_demo(p, demo_dir)
    pool = tmp_path / "pool"
    c1 = export_dataset(p, pool, source_id=sa, max_frames_per_video=3)
    assert c1["new_pool"] and (c1["added"], c1["videos"], c1["images"]) == (8, 8, 24)
    split_before = json.loads((pool / POOL_FILE).read_text())["videos"]
    c2 = export_dataset(p, pool, source_id=sb, ratios=(1, 0, 0))     # pool keeps its own ratios
    assert not c2["new_pool"] and (c2["added"], c2["videos"], c2["images"]) == (4, 12, 36)
    after = json.loads((pool / POOL_FILE).read_text())["videos"]
    assert all(after[k]["split"] == split_before[k]["split"] for k in split_before)   # no reshuffle
    c3 = export_dataset(p, pool)                                       # everything again: nothing changed
    assert (c3["added"], c3["updated"], c3["unchanged"], c3["removed"]) == (0, 0, 12, 0)
    clip = p.clips(source_id=sa)[0]
    f = min(p.labels(clip["id"]))
    p.set_label(clip["id"], f, dict(p.label(clip["id"], f), weight_g=9999))
    p.set_clip_status(p.clips(source_id=sb)[0]["id"], "skip")
    c4 = export_dataset(p, pool)
    assert (c4["updated"], c4["removed"], c4["videos"]) == (1, 1, 11)
    with open(pool / "manifest.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == c4["images"] == 33
    assert len(list((pool / "images").rglob("*.jpg"))) == 33              # old files of removed video deleted
    assert any(r["weight_g"] == "9999.0" for r in rows)
    coco = json.loads((pool / "annotations_coco.json").read_text())
    assert len(coco["annotations"]) == 33
    assert describe_pool(pool)["videos"] == 11
    p.close()


def test_evaluation_pool_grows_in_batches(tmp_path, two_folders, demo_dir):
    a, b = two_folders
    p = Project(tmp_path / "proj")
    sa, sb = scan_folder(p, a).source_id, scan_folder(p, b).source_id
    label_demo(p, demo_dir)
    pool = tmp_path / "evalpool"
    export_evaluation(p, pool, source_id=sa)
    ids1 = {v["clip_name"]: v["pool_id"] for v in json.loads((pool / POOL_FILE).read_text())["videos"].values()}
    c = export_evaluation(p, pool, source_id=sb)
    assert (c["added"], c["videos"], c["boxes"]) == (4, 12, 72)
    after = json.loads((pool / POOL_FILE).read_text())["videos"]
    assert {v["clip_name"]: v["pool_id"] for v in after.values() if v["clip_name"] in ids1} == ids1
    assert len({v["pool_id"] for v in after.values()}) == 12             # ids unique across batches
    with open(pool / "test_videos" / "metadata.csv") as fh:
        assert len(list(csv.DictReader(fh))) == 12
    assert len(list((pool / "test_videos").glob("*.mp4"))) == 12
    p.close()


def test_pool_folder_rules(tmp_path, project, demo_dir):
    label_demo(project, demo_dir)
    junk = tmp_path / "junk"
    junk.mkdir()
    (junk / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="not a FlockLabel pool"):
        export_dataset(project, junk)
    export_dataset(project, tmp_path / "ds")
    with pytest.raises(ValueError, match="dataset pool"):
        export_evaluation(project, tmp_path / "ds")


# ----------------------------------------------------------------- exports
def test_export_dataset(project, demo_dir, tmp_path):
    truth = label_demo(project, demo_dir)
    counts = export_dataset(project, tmp_path / "ds", max_frames_per_video=4)
    assert (counts["videos"], counts["images"], counts["added"]) == (12, 48, 12)
    assert sum(counts["splits"].values()) == 12
    with open(tmp_path / "ds" / "manifest.csv") as fh:
        rows = list(csv.DictReader(fh))
    by_video = {}
    for r in rows:
        by_video.setdefault(r["video"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_video.values())
    first = [r for r in rows if r["video"] == truth[0]["file"]]
    assert float(first[0]["video_median_weight_g"]) == pytest.approx(truth[0]["weight_g"], abs=1)
    coco = json.loads((tmp_path / "ds" / "annotations_coco.json").read_text())
    assert len(coco["annotations"]) == 48 and "weight_g" in coco["annotations"][0]["attributes"]
    lab = next((tmp_path / "ds" / "labels").rglob("*.txt")).read_text().split()
    assert lab[0] == "0" and all(0 < float(v) <= 1 for v in lab[1:])
    seq = json.loads(next((tmp_path / "ds" / "sequences").glob("*.json")).read_text())
    assert len(seq["frames"]) == 4


def test_export_evaluation(project, demo_dir, tmp_path):
    truth = label_demo(project, demo_dir)
    project.crop = (300, 300, 940, 380)
    counts = export_evaluation(project, tmp_path / "ev", date_from="2025-10-14", date_to="2025-10-14")
    assert counts["videos"] == 4 and counts["boxes"] == 24
    with open(tmp_path / "ev" / "test_videos" / "metadata.csv") as fh:
        meta = list(csv.DictReader(fh))
    assert float(meta[0]["weight_kg"]) == pytest.approx(truth[0]["weight_g"] / 1000, abs=0.002)
    with open(tmp_path / "ev" / "ground_truth" / "gt_boxes.csv") as fh:
        gt = [g for g in csv.DictReader(fh) if g["video_name"] == meta[0]["video_name"]]
    assert [int(g["frame_idx"]) for g in gt] == list(range(1, 7))          # 1-based, like the pipeline
    size = 0.85 + (truth[0]["weight_g"] - 1800) / 1400 * 0.35
    assert int(gt[0]["x"]) == round(bird_box(size)["x1"] - 300)           # shifted into the crop
    info = probe(tmp_path / "ev" / "test_videos" / meta[0]["video_name"])
    assert (info["width"], info["height"], info["n_frames"]) == (940, 380, 6)


def test_nothing_to_export(project, tmp_path):
    with pytest.raises(ValueError):
        export_dataset(project, tmp_path / "x")


# ------------------------------------------------------------ real footage
@pytest.mark.skipif(not REAL, reason="set FLOCKLABEL_REAL_VIDEO to run")
def test_real_video_import_label_export(tmp_path):
    vids = tmp_path / "vids"
    vids.mkdir()
    shutil.copy(REAL, vids / Path(REAL).name)
    p = Project(tmp_path / "proj")
    rep = scan_folder(p, vids)
    assert rep.added == 1 and not rep.no_date_in_name and not rep.unreadable
    c = p.clips()[0]
    frames = list(iter_frames(p.clip_path(c)))
    assert len(frames) == c["n_frames"]
    w, h = c["width"], c["height"]
    for f in (5, 6, 7):
        p.set_label(c["id"], f, {"x1": w * 0.3, "y1": h * 0.4, "x2": w * 0.45, "y2": h * 0.6,
                                 "weight_g": 2400.0, "time_ms": frames[f][2]})
    counts = export_dataset(p, tmp_path / "ds")
    assert counts["images"] == 3
    ev = export_evaluation(p, tmp_path / "ev")
    assert ev["videos"] == 1 and ev["boxes"] == 3
    out = probe(next((tmp_path / "ev" / "test_videos").glob("*.mp4")))
    assert out["n_frames"] == 3 and (out["width"], out["height"]) == (w, h)
    p.close()


# ------------------------------------------------------------ folder search
def test_folder_search_is_bounded_and_skips_system_folders(tmp_path, demo_dir):
    from flocklabel.core.video import list_videos
    root = tmp_path / "home"
    (root / "Library" / "deep").mkdir(parents=True)
    (root / "Photos.photoslibrary").mkdir()
    (root / ".hidden").mkdir()
    (root / "videos" / "day1").mkdir(parents=True)
    vid = next(demo_dir.glob("2025-10-14*.mp4"))
    for d in ("Library/deep", "Photos.photoslibrary", ".hidden", "videos/day1"):
        shutil.copy(vid, root / d / vid.name)
    for i in range(300):                                      # many empty subfolders
        (root / "junk" / f"d{i}").mkdir(parents=True)
    full = list_videos(root)
    assert full.complete and full.files == [f"videos/day1/{vid.name}"]
    quick = list_videos(root, time_budget=0.0)
    assert not quick.complete                                 # gives up instead of hanging
    stop = list_videos(root, on_progress=lambda n_dirs, n_found: False)
    assert not stop.complete and stop.folders_searched == 50


def test_empty_or_stopped_import_leaves_no_folder(tmp_path, demo_dir):
    empty = tmp_path / "empty"
    empty.mkdir()
    p = Project(tmp_path / "proj")
    rep = scan_folder(p, empty)
    assert rep.added == 0 and rep.source_id == 0 and p.sources() == []
    rep = scan_folder(p, demo_dir, progress=lambda i, n, text: False)
    assert rep.stopped and p.sources() == []
    p.add_source(empty)                                       # e.g. left behind by an older version
    p.close()
    assert Project(tmp_path / "proj").sources() == []         # tidied up on opening


# ----------------------------------------------------------- pool integrity
def _listed_but_missing(pool):
    with open(pool / "test_videos" / "metadata.csv") as fh:
        names = [r["video_name"] for r in csv.DictReader(fh)]
    return names, [n for n in names if not (pool / "test_videos" / n).is_file()]


def test_crop_that_does_not_fit_uses_full_frame(tmp_path, project, demo_dir):
    label_demo(project, demo_dir)
    project.crop = (1500, 900, 1600, 900)          # drawn on a 4K video; demo videos are 1280x720
    c = export_evaluation(project, tmp_path / "ev")
    names, missing = _listed_but_missing(tmp_path / "ev")
    assert len(names) == 12 and missing == [] and not c["failed"]
    assert any("does not fit" in w for w in c["warnings"])
    assert probe(tmp_path / "ev" / "test_videos" / names[0])["width"] == 1280


def test_unreadable_video_is_skipped_not_listed(tmp_path, two_folders, demo_dir):
    a, b = two_folders
    p = Project(tmp_path / "proj")
    scan_folder(p, a)
    label_demo(p, demo_dir)
    gone = sorted(a.glob("*.mp4"))[0]
    gone.unlink()                                   # e.g. drive unplugged during export
    damaged = sorted(a.glob("*.mp4"))[1]
    damaged.write_bytes(damaged.read_bytes()[:3000])   # cut short: frames cannot be decoded
    c = export_evaluation(p, tmp_path / "ev")
    names, missing = _listed_but_missing(tmp_path / "ev")
    assert missing == [] and len(names) == 6 and c["videos"] == 6
    assert len(c["failed"]) == 2 and any("not found" in f for f in c["failed"])
    d = export_dataset(p, tmp_path / "ds")
    assert d["videos"] == 6 and len(d["failed"]) == 2
    with open(tmp_path / "ds" / "manifest.csv") as fh:
        assert all((tmp_path / "ds" / r["image_path"]).is_file() for r in csv.DictReader(fh))
    p.close()


def test_damaged_pool_is_repaired_on_next_batch(tmp_path, project, demo_dir):
    label_demo(project, demo_dir)
    pool = tmp_path / "ev"
    export_evaluation(project, pool)
    victim = sorted((pool / "test_videos").glob("*.mp4"))[3]
    victim.unlink()                                 # what your pool looked like
    c = export_evaluation(project, pool)            # same labels, same folder
    assert c["updated"] == 1 and c["unchanged"] == 11
    names, missing = _listed_but_missing(pool)
    assert victim.name in names and missing == []
    dpool = tmp_path / "ds"
    export_dataset(project, dpool)
    next((dpool / "images").rglob("*.jpg")).unlink()
    assert export_dataset(project, dpool)["updated"] == 1
