"""Video access and folder import.

Frames are always counted in *decode order* from the start of the file. The app
and the exporters both decode sequentially, so frame numbers agree even for
variable-frame-rate NVR files whose headers report the wrong rate.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterator, Optional

import cv2
import numpy as np

from .db import Project
from .parser import parse_name

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".asf", ".dav", ".h264", ".264", ".ts"}


def probe(path: Path | str) -> dict:
    """Width, height, frame count and average fps from the container header."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return {"readable": False, "width": 0, "height": 0, "n_frames": 0, "fps": 0.0}
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = cap.read()
        return {"readable": bool(ok and w and h), "width": w, "height": h, "n_frames": n,
                "fps": fps if 0 < fps < 500 else 25.0}
    finally:
        cap.release()


def iter_frames(path: Path | str, last: Optional[int] = None) -> Iterator[tuple[int, np.ndarray, float]]:
    """Yield ``(frame_idx, bgr, time_ms)`` in decode order, up to frame ``last`` inclusive."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    try:
        idx = 0
        while last is None or idx <= last:
            ok, bgr = cap.read()
            if not ok:
                break
            yield idx, bgr, float(cap.get(cv2.CAP_PROP_POS_MSEC))
            idx += 1
    finally:
        cap.release()


@dataclass
class ImportReport:
    source_id: int = 0
    added: int = 0
    skipped_existing: int = 0
    no_date_in_name: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    stopped: bool = False


SKIP_DIRS = {"library", ".trash", "node_modules", "__pycache__", "_remuxed", "applications", "system"}
SKIP_SUFFIXES = (".photoslibrary", ".app", ".bundle", ".framework", ".pkg", ".musiclibrary", ".tvlibrary",
                 ".fcpbundle", ".imovielibrary", ".lrdata", ".xcodeproj")


@dataclass
class VideoListing:
    files: list[str]
    complete: bool          # False if stopped by the limit, the time budget or the caller
    folders_searched: int


def list_videos(folder: Path | str, limit: Optional[int] = None, time_budget: Optional[float] = None,
                on_progress: Optional[Callable[[int, int], bool]] = None) -> VideoListing:
    """Relative paths of videos under ``folder``.

    Hidden folders and system/app bundles are skipped. The search stops after
    ``limit`` videos or ``time_budget`` seconds; ``on_progress(folders, videos)``
    is called every 50 folders and may return ``False`` to stop.
    """
    folder = Path(folder)
    found: list[str] = []
    t0 = time.monotonic()
    n_dirs = 0
    for root, dirs, files in os.walk(folder, onerror=lambda e: None):
        n_dirs += 1
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() not in SKIP_DIRS
                         and not d.lower().endswith(SKIP_SUFFIXES))
        for name in sorted(files):
            if Path(name).suffix.lower() in VIDEO_EXTS and not name.startswith("."):
                found.append((Path(root) / name).relative_to(folder).as_posix())
                if limit and len(found) >= limit:
                    return VideoListing(found, False, n_dirs)
        if time_budget is not None and time.monotonic() - t0 > time_budget:
            return VideoListing(found, False, n_dirs)
        if on_progress is not None and n_dirs % 50 == 0 and on_progress(n_dirs, len(found)) is False:
            return VideoListing(found, False, n_dirs)
    return VideoListing(found, True, n_dirs)
    return found


def scan_folder(project: Project, folder: Path | str, pattern: str = "auto",
                progress: Optional[Callable[[int, int, str], bool]] = None) -> ImportReport:
    """Add every video under ``folder`` to the project (re-importing a folder adds only new files).

    The recording time comes from the file name; when the name has none, the
    file's modification date is used and the clip is marked ``file_date``.
    ``progress(i, n, name)`` may return ``False`` to stop.
    """
    folder = Path(folder)
    project.set_meta("last_import_folder", str(folder.resolve()))
    project.set_meta("pattern", pattern)
    report = ImportReport()

    def searching(n_dirs: int, n_found: int) -> bool:
        return not progress or progress(0, 0, f"Looking for videos… {n_dirs} folders searched, "
                                              f"{n_found} videos found") is not False

    listing = list_videos(folder, on_progress=searching)
    if not listing.complete:
        report.stopped = True
        return report
    files = listing.files
    if not files:                       # nothing to add: do not register an empty folder
        return report
    sid = report.source_id = project.add_source(folder)
    existing = {r[0] for r in project.conn.execute("SELECT rel_path FROM clips WHERE source_id=?", (sid,))}
    for i, rel in enumerate(files):
        if progress and progress(i, len(files), rel) is False:
            report.stopped = True
            break
        if rel in existing:
            report.skipped_existing += 1
            continue
        info = probe(folder / rel)
        if not info["readable"]:
            report.unreadable.append(rel)
        parsed = parse_name(Path(rel).name, pattern) or parse_name(rel, pattern)
        if parsed:
            start, source = parsed.start, "filename"
        else:
            start = datetime.fromtimestamp(os.path.getmtime(folder / rel)).replace(microsecond=0)
            source = "file_date"
            report.no_date_in_name.append(rel)
        dur = info["n_frames"] / info["fps"] if info["fps"] else 0.0
        end = parsed.end if parsed and parsed.end else start + timedelta(seconds=dur)
        project.add_clip(source_id=sid, rel_path=rel, start_local=start.isoformat(timespec="seconds"),
                         end_local=end.isoformat(timespec="seconds"), fps=info["fps"],
                         n_frames=info["n_frames"], width=info["width"], height=info["height"],
                         time_source=source, readable=int(info["readable"]))
        existing.add(rel)
        report.added += 1
    if progress:
        progress(len(files), len(files), "")
    if not project.clips(source_id=sid):        # stopped before anything was added: leave no empty folder
        with project.tx():
            project.conn.execute("DELETE FROM sources WHERE id=?", (sid,))
        report.source_id = 0
    return report
