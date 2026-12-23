from __future__ import annotations

import hashlib
import json
import time

from pallas_plugin_draw import draw_archive


def test_archive_rebuilds_legacy_retention_and_unique_identifiers(tmp_path, monkeypatch):
    monkeypatch.setattr(draw_archive, "archive_dir", lambda: tmp_path)
    monkeypatch.setattr(draw_archive, "_MAX_TOTAL_BYTES", 100)
    now = time.time()
    stale = tmp_path / f"{int((now - 31 * 86400) * 1000)}_2_3.png"
    stale.write_bytes(b"old")
    external = tmp_path.parent / "draw-archive-external.dat"
    external.write_bytes(b"leave intact")
    (tmp_path / f"{int(now * 1000)}_99_99.png").symlink_to(external)
    (tmp_path / "index.json").write_text(json.dumps([{"path": str(external), "size": 1000, "ts": 1}]))
    draw_archive._persist_sync(b"first", 2, 3, 1, "task", now)
    draw_archive._persist_sync(b"second", 2, 3, 1, "task", now)
    entries = draw_archive.archive_entries()
    assert len(entries) == 2
    wanted = hashlib.sha256(json.dumps(["task", 1, 2, 3, now], separators=(",", ":")).encode()).hexdigest()
    assert all(wanted in item["path"] for item in entries)
    assert entries[0]["path"] != entries[1]["path"]
    assert not stale.exists() and external.exists()
