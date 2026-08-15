"""Staleness guard on the on-disk aggregate cache (``DiskCache``).

``aggregate.pt`` is a positional list, one entry per row of ``group_indices``, and
nothing else on disk records how many rows it was built from. Before this guard the
only reuse check was "does the file exist", so a cache built when a concept held N
images was served straight back after the concept grew to N+1 -- and the mismatch
surfaced as an ``IndexError`` inside ``get_item``, one module and many frames away
from the cause.

These tests drive the real validator through its name-mangled entry point with a
hand-built module (no pipeline, no torch device, no VAE), so they run anywhere the
package imports. Run with pytest or directly: ``python tests/test_disk_cache_staleness.py``.
"""

import contextlib
import io
import os
import tempfile
import types

import torch

from mgds.pipelineModules.DiskCache import DiskCache

GROUP = "group-key"


def _module(tmp_dir, cached_rows):
    """A DiskCache wired up just enough to validate a cache dir: one group of
    ``cached_rows`` rows, one variation, everything else left inert."""
    module = DiskCache(cache_dir=tmp_dir, aggregate_names=["crop_resolution"], cache_label="image latents")
    module.pipeline = types.SimpleNamespace(device=torch.device("cpu"))
    module.group_variations = {GROUP: 1}
    module.group_indices = {GROUP: list(range(cached_rows))}
    return module


def _validate(module):
    """The private validator: ``None`` means "rebuild", a list means "reuse"."""
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result = module._DiskCache__load_cached_aggregate(GROUP, 0)
    return result, out.getvalue()


def _write_aggregate(tmp_dir, entries):
    cache_dir = os.path.join(tmp_dir, GROUP, "variation-0")
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(entries, os.path.join(cache_dir, "aggregate.pt"))
    return cache_dir


def test_absent_cache_dir_rebuilds():
    with tempfile.TemporaryDirectory() as tmp_dir:
        result, _ = _validate(_module(tmp_dir, cached_rows=3))
        assert result is None, "a cache that was never written must rebuild"


def test_dir_without_aggregate_rebuilds():
    with tempfile.TemporaryDirectory() as tmp_dir:
        # split files present but the run died before aggregate.pt was saved
        os.makedirs(os.path.join(tmp_dir, GROUP, "variation-0"), exist_ok=True)
        result, _ = _validate(_module(tmp_dir, cached_rows=3))
        assert result is None, "an interrupted cache (no aggregate.pt) must rebuild"


def test_matching_length_is_reused():
    with tempfile.TemporaryDirectory() as tmp_dir:
        entries = [{"crop_resolution": (1, 512, 512)} for _ in range(3)]
        _write_aggregate(tmp_dir, entries)
        result, log = _validate(_module(tmp_dir, cached_rows=3))
        assert result is not None, "an intact same-length cache must be reused"
        assert len(result) == 3
        assert log == "", "a cache hit must not announce anything"


def test_shorter_aggregate_rebuilds():
    """The reported bug: images added to the concept after the cache was built."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        _write_aggregate(tmp_dir, [{"crop_resolution": (1, 512, 512)} for _ in range(32)])
        result, log = _validate(_module(tmp_dir, cached_rows=33))
        assert result is None, "a cache shorter than the concept must rebuild, not IndexError"
        assert "32" in log and "33" in log, f"the mismatch should be reported, got: {log!r}"


def test_longer_aggregate_rebuilds():
    """The mirror case: images removed. Indexing would succeed but serve the wrong
    rows, so a longer cache is just as stale as a shorter one."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        _write_aggregate(tmp_dir, [{"crop_resolution": (1, 512, 512)} for _ in range(40)])
        result, _ = _validate(_module(tmp_dir, cached_rows=33))
        assert result is None, "a cache longer than the concept must rebuild"


def test_corrupt_aggregate_rebuilds():
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache_dir = _write_aggregate(tmp_dir, [{"crop_resolution": (1, 512, 512)}])
        with open(os.path.join(cache_dir, "aggregate.pt"), "wb") as fh:
            fh.write(b"not a torch archive")
        result, _ = _validate(_module(tmp_dir, cached_rows=1))
        assert result is None, "an unreadable cache must rebuild rather than raise"


def test_empty_concept_with_empty_cache_is_reused():
    """A degenerate but legal cache: zero rows on both sides is a hit, not a miss."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        _write_aggregate(tmp_dir, [])
        result, _ = _validate(_module(tmp_dir, cached_rows=0))
        assert result == [], "an empty cache for an empty concept must be reused"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    raise SystemExit(1 if failures else 0)
