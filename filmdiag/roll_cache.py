"""Local, disposable analysis cache. Image bytes and measurements stay on this device."""

from contextlib import closing
from hashlib import sha256
from importlib.resources import files
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np


# Bump when the analysis, input decoding or stored representation changes.
CACHE_VERSION = 1


def digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class RollCache:
    def __init__(self, scans, config):
        self.scans = scans
        self.config = (config, sha256(files("filmdiag").joinpath("lighting.toml").read_bytes()).hexdigest())
        base = Path(os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME")
                    or Path.home() / ".cache")
        self.file = base / "FilmDiag" / "cache" / (digest([os.path.normcase(p) for p in scans]) + ".sqlite")
        self.stamp = self.source_stamp()

    def source_stamp(self):
        stats = [p.stat() for p in self.scans]
        return digest([CACHE_VERSION, self.config,
                       [[s.st_size, s.st_mtime_ns, s.st_ino] for s in stats]])

    def load(self):
        if not self.file.is_file():
            return None
        try:
            with closing(sqlite3.connect(self.file.as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("BEGIN")
                stamp, common = db.execute("SELECT stamp, common FROM roll").fetchone()
                if stamp != self.stamp:
                    return None
                frames = []
                for measured, params, width, height, rows, cols, data in db.execute(
                        "SELECT * FROM frames ORDER BY rowid"):
                    if not (0 < rows <= 256 and 0 < cols <= 256 and width > 0 and height > 0):
                        return None
                    image = np.frombuffer(data, dtype="<u2").reshape(rows, cols, 3)
                    frames.append((json.loads(measured), json.loads(params), (width, height), image))
                if len(frames) == len(self.scans):
                    return json.loads(common), frames
        except (OSError, sqlite3.Error, ValueError, TypeError):
            pass
        return None

    def save(self, common, frames):
        try:
            if self.stamp != self.source_stamp():
                return
            self.file.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.file.parent) as tmp:
                draft = Path(tmp) / "analysis.sqlite"
                with closing(sqlite3.connect(draft)) as db, db:
                    db.execute("CREATE TABLE roll(stamp TEXT, common TEXT)")
                    db.execute("INSERT INTO roll VALUES (?, ?)", (self.stamp, json.dumps(common)))
                    db.execute("CREATE TABLE frames(measured TEXT, params TEXT, width INTEGER, "
                               "height INTEGER, rows INTEGER, cols INTEGER, image BLOB)")
                    db.execute("CREATE TABLE overrides(frame TEXT, scene TEXT, measured TEXT, "
                               "PRIMARY KEY(frame, scene))")
                    for measured, params, (w, h), image in frames:
                        rows, cols = image.shape[:2]
                        db.execute("INSERT INTO frames VALUES (?,?,?,?,?,?,?)",
                                   (json.dumps(measured), json.dumps(params), w, h, rows, cols,
                                    image.astype("<u2", copy=False).tobytes()))
                draft.replace(self.file)
        except (sqlite3.Error, OSError):
            pass  # A read-only or full cache volume does not prevent editing.

    def group(self, name, scene):
        if not self.file.is_file():
            return None
        try:
            with closing(sqlite3.connect(self.file.as_uri() + "?mode=ro", uri=True)) as db:
                row = db.execute("SELECT measured FROM overrides, roll "
                                 "WHERE frame=? AND scene=? AND stamp=?", (name, scene, self.stamp)).fetchone()
                if row:
                    return json.loads(row[0])
        except (sqlite3.Error, OSError, ValueError):
            pass
        return None

    def remember_group(self, name, scene, measured):
        try:
            with closing(sqlite3.connect(self.file.as_uri() + "?mode=rw", uri=True)) as db, db:
                db.execute("INSERT OR REPLACE INTO overrides SELECT ?,?,? FROM roll WHERE stamp=?",
                           (name, scene, json.dumps(measured), self.stamp))
        except (sqlite3.Error, OSError):
            pass
