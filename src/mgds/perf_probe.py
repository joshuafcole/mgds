"""Lightweight, env-gated performance probe shared by mgds and OneTrainer.

Enable with ``OT_PERF=1``. When disabled, every method is a cheap no-op so it
is safe to leave the hooks in place for normal runs.

Outputs newline-delimited JSON:
  - one row per training step  (``kind="step"``)   -> see step_begin/step_end
  - one row per cache variation (``kind="cache"``)  -> see cache_variation
to ``$OT_PERF_OUT`` (default ``ot_perf.jsonl`` in the cwd).

Design notes
------------
* Training regions are timed with CUDA events and resolved with a *single*
  ``cuda.synchronize`` per step (in ``step_end``) to keep overhead low.
* Caching runs across dataloader worker threads, so the per-image accumulators
  are guarded by a lock and use wall-clock timing.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager

try:
    import torch
except Exception:  # torch should always be present, but never let the probe break a run
    torch = None


def _truthy(v: str | None) -> bool:
    return v is not None and v.lower() not in ("", "0", "false", "no", "off")


class _PerfProbe:
    def __init__(self) -> None:
        self.enabled = _truthy(os.environ.get("OT_PERF"))
        self.out_path = os.environ.get("OT_PERF_OUT", "ot_perf.jsonl")
        # step index at which to dump a full torch.profiler chrome trace (-1 = never)
        self.profile_step = int(os.environ.get("OT_PROFILE_STEP", "-1"))
        # alternatively, capture the FIRST step (at/after profile_step, which then acts as a
        # compile-warmup floor) whose latent token count >= this threshold. Lets us trace the
        # first VRAM-saturating high-res step without knowing its exact global index up front --
        # essential when a saturating run is ~0.01 it/s and waiting for a fixed late step is hours.
        self.profile_min_tokens = int(os.environ.get("OT_PROFILE_MIN_TOKENS", "0"))
        self._profiled = False  # latch: capture exactly one trace
        self._cuda = bool(self.enabled and torch is not None and torch.cuda.is_available())

        # per-step (main thread) state
        self._events: list[tuple[str, "torch.cuda.Event", "torch.cuda.Event"]] = []
        self._wall: dict[str, float] = {}
        self._notes: dict[str, object] = {}
        self._counters: dict[str, int] = {}
        self._step_idx: int = -1
        self._step_t0: float = 0.0
        self._last_step_end: float | None = None
        self._recompile_base: int | None = None

        # caching (cross-thread) state
        self._lock = threading.Lock()
        self._cache_items = 0
        self._cache_pixels = 0
        self._cache_seconds = 0.0

        self._fh = None
        if self.enabled:
            try:
                self._fh = open(self.out_path, "a", buffering=1)
                print(f"[perf] enabled -> {os.path.abspath(self.out_path)} (cuda={self._cuda})")
            except Exception as e:  # pragma: no cover
                print(f"[perf] could not open {self.out_path}: {e}")
                self.enabled = False

    # ---- output ----------------------------------------------------------
    def _write(self, row: dict) -> None:
        if self._fh is None:
            return
        try:
            self._fh.write(json.dumps(row) + "\n")
        except Exception:
            pass

    # ---- training-step API ----------------------------------------------
    def step_begin(self, step_idx: int) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        self._step_idx = step_idx
        self._events.clear()
        self._wall.clear()
        self._notes.clear()
        self._counters.clear()
        self._step_t0 = now
        # gap since the previous step finished == time the GPU waited for data/host work
        self._notes["data_wait_ms"] = None if self._last_step_end is None else (now - self._last_step_end) * 1e3
        if self._cuda:
            torch.cuda.reset_peak_memory_stats()

    @contextmanager
    def region(self, name: str):
        if not self.enabled:
            yield
            return
        if self._cuda:
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            try:
                yield
            finally:
                e.record()
                self._events.append((name, s, e))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                self._wall[name] = self._wall.get(name, 0.0) + (time.perf_counter() - t0)

    def tic(self, name: str) -> None:
        """Single-line region start; pair with toc(name). Avoids reindenting calls."""
        if not self.enabled:
            return
        if self._cuda:
            s = torch.cuda.Event(enable_timing=True)
            s.record()
            self._wall[f"__tic__{name}"] = s  # stash start event under a private key
        else:
            self._wall[f"__tic__{name}"] = time.perf_counter()

    def toc(self, name: str) -> None:
        if not self.enabled:
            return
        start = self._wall.pop(f"__tic__{name}", None)
        if start is None:
            return
        if self._cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self._events.append((name, start, e))
        else:
            self._wall[name] = self._wall.get(name, 0.0) + (time.perf_counter() - start)

    def note(self, key: str, value) -> None:
        if self.enabled:
            self._notes[key] = value

    def incr(self, key: str, amount: int = 1) -> None:
        if self.enabled:
            self._counters[key] = self._counters.get(key, 0) + amount

    def step_end(self) -> None:
        if not self.enabled or self._step_idx < 0:
            return
        row = {"kind": "step", "step": self._step_idx}
        if self._cuda:
            torch.cuda.synchronize()
            for name, s, e in self._events:
                row[f"{name}_ms"] = round(s.elapsed_time(e), 3)
            row["vram_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            row["vram_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        for name, secs in self._wall.items():
            if name.startswith("__tic__") or not isinstance(secs, float):
                continue  # unbalanced tic without a toc -- skip
            row[f"{name}_ms"] = round(secs * 1e3, 3)
        now = time.perf_counter()
        row["step_total_ms"] = round((now - self._step_t0) * 1e3, 3)
        row["recompiles"] = self._read_recompiles_delta()
        row.update(self._counters)
        row.update(self._notes)
        self._write(row)
        self._last_step_end = now
        self._step_idx = -1

    def should_profile(self, step_idx: int, tokens: int | None = None) -> bool:
        """True for the one step that should capture a full chrome trace.

        Two modes (latched so it fires exactly once):
          * OT_PROFILE_MIN_TOKENS<=0 (default): exact match on OT_PROFILE_STEP.
          * OT_PROFILE_MIN_TOKENS>0: first step at/after OT_PROFILE_STEP (warmup floor,
            0 if unset) whose ``tokens`` reaches the threshold -- catches the first
            high-res / VRAM-saturating bucket without pinning an exact step index.
        """
        if not self.enabled or self._profiled:
            return False
        if self.profile_min_tokens > 0:
            floor = self.profile_step if self.profile_step >= 0 else 0
            hit = step_idx >= floor and tokens is not None and tokens >= self.profile_min_tokens
        else:
            hit = step_idx == self.profile_step
        if hit:
            self._profiled = True
        return hit

    def _read_recompiles_delta(self) -> int | None:
        if torch is None:
            return None
        try:  # best-effort; key layout varies across torch versions
            cur = int(torch._dynamo.utils.counters["frames"]["ok"])
        except Exception:
            return None
        if self._recompile_base is None:
            self._recompile_base = cur
            return 0
        delta = cur - self._recompile_base
        self._recompile_base = cur
        return delta

    # ---- caching API (called from worker threads) ------------------------
    def cache_image(self, pixels: int, seconds: float) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._cache_items += 1
            self._cache_pixels += int(pixels)
            self._cache_seconds += seconds

    def cache_variation(self, label: str, group: int, variation: int, items: int, seconds: float) -> None:
        """One row per cached (group, variation) build -- the authoritative wall-clock."""
        if not self.enabled:
            return
        with self._lock:
            mp = self._cache_pixels / 1e6
            row = {
                "kind": "cache",
                "label": label,
                "group": group,
                "variation": variation,
                "items": items,
                "wall_s": round(seconds, 2),
                "items_per_s": round(items / seconds, 2) if seconds > 0 else None,
                # cumulative across images encoded since the last reset (pixels-weighted view)
                "encoded_mp": round(mp, 1),
                "mp_per_s_encode": round(mp / self._cache_seconds, 2) if self._cache_seconds > 0 else None,
            }
            self._cache_items = 0
            self._cache_pixels = 0
            self._cache_seconds = 0.0
        self._write(row)


perf = _PerfProbe()
