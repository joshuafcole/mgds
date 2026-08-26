"""Concurrent tokenization must not collide (``RuntimeError: Already borrowed``).

A HuggingFace *fast* tokenizer wraps a Rust ``Tokenizer`` behind a RefCell.
Installing a padding/truncation strategy takes a mutable borrow; encoding takes
an immutable one. ``DiskCache`` runs ``Tokenize`` on ``dataloader_threads``
workers over one shared tokenizer, so before ``tokenizer_lock`` the two borrows
could overlap and the Rust side refused the whole call.

The stand-in below is not a mock of the tokenizer's *behaviour* -- it computes no
tokens and mirrors no transformers logic. It is an instrument for one property:
it raises the moment two threads are inside it at once, which is precisely what
the lock has to prevent. The control test drives it *without* the lock and
asserts it does collide, so a lock that stopped being applied could not leave
this suite green.

Run with pytest or directly: ``python tests/test_tokenizer_thread_safety.py``.
"""

import threading
import time
import types

import torch

from mgds.pipelineModules.Tokenize import Tokenize
from mgds.util.tokenizerLock import tokenizer_lock

THREADS = 8
# Long enough that every worker is inside the call together on any machine this
# runs on; short enough that the suite does not notice.
DWELL = 0.02


class _SingleEntrantTokenizer:
    """Raises if a second thread enters while one is already inside."""

    def __init__(self):
        self.calls = 0
        self.collisions = 0
        self._inside = 0

    def __call__(self, text, padding=None, truncation=None, max_length=None, return_tensors=None):
        self._inside += 1
        try:
            if self._inside > 1:
                self.collisions += 1
                raise RuntimeError("Already borrowed")
            time.sleep(DWELL)
            self.calls += 1
        finally:
            self._inside -= 1
        ids = torch.zeros((1, max_length or 4), dtype=torch.long)
        return types.SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))


def _module(tokenizer):
    """A Tokenize wired up just enough to run: one constant caption, cpu device."""
    module = Tokenize(
        in_name="prompt",
        tokens_out_name="tokens",
        mask_out_name="mask",
        tokenizer=tokenizer,
        max_token_length=8,
    )
    module.pipeline = types.SimpleNamespace(device=torch.device("cpu"))
    module._get_previous_item = lambda variation, name, index: "a caption"
    return module


def _run(fn):
    """Run ``fn`` on THREADS threads; return the exceptions they raised."""
    errors = []
    barrier = threading.Barrier(THREADS)

    def worker(i):
        barrier.wait()
        try:
            fn(i)
        except Exception as e:  # noqa: BLE001 - the assertion is about what escapes
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def test_concurrent_get_item_does_not_collide():
    tokenizer = _SingleEntrantTokenizer()
    module = _module(tokenizer)

    errors = _run(lambda i: module.get_item(0, i))

    assert errors == [], f"concurrent tokenization collided: {errors}"
    assert tokenizer.collisions == 0
    assert tokenizer.calls == THREADS


def test_control_the_same_calls_collide_without_the_lock():
    """The mutation check: unlocked, this instrument does fire."""
    tokenizer = _SingleEntrantTokenizer()

    errors = _run(lambda i: tokenizer("a caption", max_length=8))

    assert errors, "the stand-in never collided — it cannot witness the fix"
    assert all("Already borrowed" in str(e) for e in errors)


def test_lock_is_per_tokenizer_and_weakly_held():
    import weakref

    from mgds.util import tokenizerLock

    a, b = _SingleEntrantTokenizer(), _SingleEntrantTokenizer()
    assert tokenizer_lock(a) is tokenizer_lock(a)
    assert tokenizer_lock(a) is not tokenizer_lock(b)

    ref = weakref.ref(a)
    del a
    assert ref() is None, "a discarded tokenizer must not be pinned by its lock"
    assert len(tokenizerLock._LOCKS) >= 1  # b's lock survives


if __name__ == "__main__":
    test_concurrent_get_item_does_not_collide()
    test_control_the_same_calls_collide_without_the_lock()
    test_lock_is_per_tokenizer_and_weakly_held()
    print("ok")
