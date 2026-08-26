"""Concurrent tokenization must not collide (``RuntimeError: Already borrowed``).

A HuggingFace *fast* tokenizer wraps a Rust ``Tokenizer`` behind a RefCell.
Installing a padding/truncation strategy takes a mutable borrow; encoding takes
an immutable one. A caching pipeline runs ``Tokenize`` on several dataloader
threads over one shared tokenizer, so without ``tokenizer_lock`` the two borrows
can overlap and the Rust side refuses the whole call.

The stand-in below is not a mock of the tokenizer's *behaviour* -- it computes no
tokens and mirrors no transformers logic. It is an instrument for one property:
it raises the moment two threads are inside it at once, which is precisely what
the lock has to prevent. The control test drives it *without* the lock and
asserts it does collide, so a lock that stopped being applied could not leave
this suite green.

``apply_chat_template`` gets its own test because it takes the same borrow, and
a lock drawn around only the encode call would leave it racing while every other
test here stayed green.
"""

import threading
import time
import types

import torch

from mgds.pipelineModules.Tokenize import Tokenize

THREADS = 8
# Long enough that every worker is inside the call together on any machine this
# runs on; short enough that the suite does not notice.
DWELL = 0.02


class _SingleEntrantTokenizer:
    """Raises if a second thread is inside *any* of its entry points.

    Both methods share one occupancy counter on purpose: the real object shares
    one RefCell between them, so a lock that guards only one is not a fix.
    """

    def __init__(self):
        self.calls = 0
        self.template_calls = 0
        self.collisions = 0
        self._inside = 0

    def _enter(self):
        self._inside += 1
        if self._inside > 1:
            self.collisions += 1
            self._inside -= 1
            raise RuntimeError("Already borrowed")
        time.sleep(DWELL)

    def _leave(self):
        self._inside -= 1

    def __call__(self, text, padding=None, truncation=None, max_length=None, return_tensors=None):
        self._enter()
        try:
            self.calls += 1
        finally:
            self._leave()
        ids = torch.zeros((1, max_length or 4), dtype=torch.long)
        return types.SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        self._enter()
        try:
            self.template_calls += 1
        finally:
            self._leave()
        return messages[0]["content"]


def _module(tokenizer, apply_chat_template=None):
    """A Tokenize wired up just enough to run: one constant caption, cpu device."""
    module = Tokenize(
        in_name="prompt",
        tokens_out_name="tokens",
        mask_out_name="mask",
        tokenizer=tokenizer,
        max_token_length=8,
        apply_chat_template=apply_chat_template,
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


def test_concurrent_get_item_with_a_chat_template_does_not_collide():
    """``apply_chat_template`` borrows the same Rust state the encode call does."""
    tokenizer = _SingleEntrantTokenizer()
    module = _module(tokenizer, apply_chat_template=lambda text: [{"role": "user", "content": text}])

    errors = _run(lambda i: module.get_item(0, i))

    assert errors == [], f"chat templating collided: {errors}"
    assert tokenizer.collisions == 0
    assert tokenizer.template_calls == THREADS
    assert tokenizer.calls == THREADS


def test_control_the_same_calls_collide_without_the_lock():
    """The instrument's own check: unlocked, these calls do collide."""
    tokenizer = _SingleEntrantTokenizer()

    errors = _run(lambda i: tokenizer("a caption", max_length=8))

    assert errors, "the stand-in never collided - it cannot witness the fix"
    assert all("Already borrowed" in str(e) for e in errors)


def test_the_lock_is_shared_by_every_module_wrapping_one_tokenizer():
    """One lock per tokenizer, not per Tokenize - two modules must contend."""
    shared = _SingleEntrantTokenizer()
    other = _SingleEntrantTokenizer()

    first, second = _module(shared), _module(shared)

    assert first.tokenizer_lock is second.tokenizer_lock
    assert first.tokenizer_lock is not _module(other).tokenizer_lock

    # ...and two *different* modules over one tokenizer still serialise.
    modules = [first, second]
    errors = _run(lambda i: modules[i % 2].get_item(0, i))

    assert errors == [], f"two modules over one tokenizer collided: {errors}"
    assert shared.collisions == 0
