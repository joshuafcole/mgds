"""Serialize concurrent encode calls on a shared HuggingFace *fast* tokenizer.

A ``PreTrainedTokenizerFast`` is not safe to call from several threads at once.
Every call routes through ``set_truncation_and_padding``, which mutates the
underlying Rust ``Tokenizer`` (``enable_padding`` / ``enable_truncation``)
whenever the requested settings differ from the ones currently installed. That
mutation takes a *mutable* borrow of a value another thread may be holding an
immutable borrow of, inside ``encode`` -- and the Rust side refuses rather than
racing::

    RuntimeError: Already borrowed

``DiskCache`` fans the tokenization pipeline out across ``dataloader_threads``
workers, so the window is real. It is widest on the *first* batch of a cache
pass: padding starts unset, so every thread wants to install it at once. Once
installed, ``set_truncation_and_padding`` short-circuits and the collision
stops -- which is why the failure looks intermittent, and why a green re-run is
not evidence that it is fixed.

The lock is keyed on the tokenizer *object*: two pipeline modules can share one
tokenizer (and two different tokenizers must not block each other). Weak keys,
so a discarded tokenizer takes its lock with it. Tokenizers hash by identity,
which is what makes them usable as keys here.

This is the tokenizer-side twin of OneTrainer's ``apply_thread_safe_forward``
(``modules/util/thread_safety.py``), which locks the text encoder's ``forward``
for the same reason. It cannot be written the same way: ``tokenizer(...)``
resolves ``__call__`` on the *type*, so an instance-level wrapper is never
consulted -- the caller has to hold the lock.
"""

import threading
import weakref
from typing import Any

_LOCKS: "weakref.WeakKeyDictionary[Any, threading.Lock]" = weakref.WeakKeyDictionary()
_LOCKS_GUARD = threading.Lock()


def tokenizer_lock(tokenizer: Any) -> threading.Lock:
    """The lock guarding ``tokenizer``, created on first use.

    Idempotent and thread-safe: concurrent first-callers agree on one lock.
    """
    with _LOCKS_GUARD:
        lock = _LOCKS.get(tokenizer)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[tokenizer] = lock
        return lock
