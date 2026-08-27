"""Unit tests for mgds.perf_probe.

Two things matter most here:
  * OT_PERF unset must add zero cost -- every call becomes a no-op.
  * The probe's own aggregation (items/s, MP/s) and the OT_PROFILE_MIN_TOKENS
    latch are pure logic and fully testable without any GPU or model.

All "enabled" tests force the module's ``torch`` binding to ``None`` so they
run identically on a CPU-only box or one with a GPU mid-training-run --
CUDA is never touched.
"""

import json

import pytest

import mgds.perf_probe as perf_probe
from mgds.perf_probe import PerfProbe, _truthy


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ("OT_PERF", "OT_PERF_OUT", "OT_PROFILE_STEP", "OT_PROFILE_MIN_TOKENS"):
        monkeypatch.delenv(key, raising=False)


# ---- _truthy ---------------------------------------------------------------

@pytest.mark.parametrize("value", [None, "", "0", "false", "False", "no", "off"])
def test_truthy_false_values(value):
    assert _truthy(value) is False


@pytest.mark.parametrize("value", ["1", "true", "True", "yes", "on", "anything"])
def test_truthy_true_values(value):
    assert _truthy(value) is True


# ---- OT_PERF unset: zero cost -----------------------------------------------

def test_disabled_probe_is_free_of_side_effects(monkeypatch, tmp_path):
    """OT_PERF unset: every call is a no-op -- no file, no exception, no state."""
    out = tmp_path / "should_not_exist.jsonl"
    monkeypatch.setenv("OT_PERF_OUT", str(out))
    probe = PerfProbe()
    assert probe.enabled is False
    assert probe._fh is None

    probe.step_begin(0)
    with probe.region("fwd"):
        pass
    probe.tic("x")
    probe.toc("x")
    probe.note("k", 1)
    probe.incr("k")
    probe.step_end()
    probe.cache_image(100, 0.5)
    probe.cache_variation("lat", 0, 0, 1, 1.0)
    assert probe.should_profile(0) is False
    assert probe.should_profile(999_999, tokens=999_999) is False

    assert not out.exists()


# ---- caching aggregation arithmetic -----------------------------------------

def test_enabled_probe_writes_jsonl_cache_row(monkeypatch, tmp_path):
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("OT_PERF", "1")
    monkeypatch.setenv("OT_PERF_OUT", str(out))
    monkeypatch.setattr(perf_probe, "torch", None)  # force the no-cuda / wall-clock branch
    probe = PerfProbe()
    assert probe.enabled is True
    assert probe._cuda is False

    # cache_image's own `seconds` (per-image encode time, summed into _cache_seconds)
    # is independent of cache_variation's `seconds` (the whole build's wall clock).
    probe.cache_image(1000 * 1000, 0.1)  # 1.0 MP, 0.1s of encode time tracked
    probe.cache_variation("latents", group=2, variation=1, items=4, seconds=2.0)

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "cache"
    assert row["label"] == "latents"
    assert row["group"] == 2
    assert row["variation"] == 1
    assert row["items"] == 4
    assert row["wall_s"] == 2.0
    assert row["items_per_s"] == 2.0       # 4 items / 2.0s wall
    assert row["encoded_mp"] == 1.0        # 1e6 px == 1.0 MP
    assert row["mp_per_s_encode"] == 10.0  # 1.0 MP / 0.1s of accumulated encode time


def test_cache_variation_resets_the_pixel_accumulator(monkeypatch, tmp_path):
    """The pixel/seconds accumulator is per (group, variation) build, not cumulative forever."""
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("OT_PERF", "1")
    monkeypatch.setenv("OT_PERF_OUT", str(out))
    monkeypatch.setattr(perf_probe, "torch", None)
    probe = PerfProbe()

    probe.cache_image(1000 * 1000, 1.0)
    probe.cache_variation("latents", group=0, variation=0, items=1, seconds=1.0)
    probe.cache_image(2000 * 1000, 1.0)
    probe.cache_variation("latents", group=0, variation=1, items=1, seconds=1.0)

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0]["encoded_mp"] == 1.0
    assert rows[1]["encoded_mp"] == 2.0  # not 3.0 -- the first build's pixels were consumed


def test_cache_variation_handles_zero_seconds(monkeypatch, tmp_path):
    """Division-by-zero guard: a zero-second build reports rates as None, not a crash."""
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("OT_PERF", "1")
    monkeypatch.setenv("OT_PERF_OUT", str(out))
    monkeypatch.setattr(perf_probe, "torch", None)
    probe = PerfProbe()

    probe.cache_variation("latents", group=0, variation=0, items=3, seconds=0.0)
    row = json.loads(out.read_text().splitlines()[0])
    assert row["items_per_s"] is None
    assert row["mp_per_s_encode"] is None


# ---- step lifecycle (wall-clock branch) -------------------------------------

def test_step_lifecycle_records_wall_clock_regions(monkeypatch, tmp_path):
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("OT_PERF", "1")
    monkeypatch.setenv("OT_PERF_OUT", str(out))
    monkeypatch.setattr(perf_probe, "torch", None)
    probe = PerfProbe()

    probe.step_begin(7)
    with probe.region("forward"):
        pass
    probe.note("batch_size", 4)
    probe.incr("skipped", 2)
    probe.step_end()

    row = json.loads(out.read_text().splitlines()[0])
    assert row["kind"] == "step"
    assert row["step"] == 7
    assert "forward_ms" in row
    assert row["batch_size"] == 4
    assert row["skipped"] == 2
    assert row["recompiles"] is None  # torch is None -> dynamo counters unreadable
    assert row["data_wait_ms"] is None  # first step, no previous step_end yet


# ---- OT_PROFILE_MIN_TOKENS latch --------------------------------------------

def test_profile_min_tokens_latches_once(monkeypatch, tmp_path):
    """Fires on the first qualifying step, and never again."""
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("OT_PERF", "1")
    monkeypatch.setenv("OT_PERF_OUT", str(out))
    monkeypatch.setenv("OT_PROFILE_MIN_TOKENS", "1000")
    monkeypatch.setattr(perf_probe, "torch", None)
    probe = PerfProbe()

    assert probe.should_profile(0, tokens=500) is False    # below threshold
    assert probe.should_profile(1, tokens=1000) is True    # first qualifying step -- fires
    assert probe.should_profile(2, tokens=5000) is False   # latched: never fires again
    assert probe.should_profile(3, tokens=1000) is False


def test_profile_min_tokens_respects_warmup_floor(monkeypatch, tmp_path):
    """OT_PROFILE_STEP acts as a warmup floor under token-threshold mode."""
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("OT_PERF", "1")
    monkeypatch.setenv("OT_PERF_OUT", str(out))
    monkeypatch.setenv("OT_PROFILE_MIN_TOKENS", "1000")
    monkeypatch.setenv("OT_PROFILE_STEP", "5")
    monkeypatch.setattr(perf_probe, "torch", None)
    probe = PerfProbe()

    # qualifying tokens, but before the warmup floor -- must not fire yet
    assert probe.should_profile(3, tokens=5000) is False
    assert probe.should_profile(5, tokens=5000) is True
    assert probe.should_profile(6, tokens=5000) is False


def test_profile_step_exact_match_when_min_tokens_unset(monkeypatch, tmp_path):
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("OT_PERF", "1")
    monkeypatch.setenv("OT_PERF_OUT", str(out))
    monkeypatch.setenv("OT_PROFILE_STEP", "10")
    monkeypatch.setattr(perf_probe, "torch", None)
    probe = PerfProbe()

    assert probe.should_profile(9) is False
    assert probe.should_profile(10) is True
    assert probe.should_profile(10) is False  # latched


def test_disabled_cache_variation_does_not_touch_accumulator_state(monkeypatch, tmp_path):
    """A disabled probe must do NOTHING, not just "write nothing".

    ``_write`` independently no-ops when ``self._fh is None`` (set only in
    ``__init__`` when disabled), so a missing top-level ``if not self.enabled:
    return`` inside ``cache_variation`` is invisible to a file-existence
    check alone -- it would still acquire the lock, build the row dict, and
    reset the cross-thread pixel/seconds accumulator, all for a value nobody
    asked for and nobody will read. Assert on the accumulator directly.
    """
    out = tmp_path / "should_not_exist.jsonl"
    monkeypatch.setenv("OT_PERF_OUT", str(out))
    probe = PerfProbe()
    assert probe.enabled is False

    probe._cache_pixels = 12345  # simulate state left by an earlier cache_image call
    probe.cache_variation("lat", 0, 0, 1, 1.0)

    assert probe._cache_pixels == 12345  # untouched -- disabled means nothing runs
