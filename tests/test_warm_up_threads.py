# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""While an entry warms up, another thread's FlyDSL launches run and the warm-up's own calls launch nothing, in each
pass of the warm-up (amd_kernels.warm_up); in a compile-only process nothing launches."""

import threading
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import torch

from amd_kernels import warm_up
from amd_kernels.common import buffer_ops


@flyc.kernel(name="warm_up_threads_store", known_block_size=[64, 1, 1])
def _store_kernel(addr: fx.Int64, v: fx.Int32):
    tx = fx.thread_idx.x
    r = buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=4)
    if tx == 0:
        buffer_ops.buffer_store(v, r, 0)


@flyc.jit
def store(addr: fx.Int64, v: fx.Int32, stream: fx.Stream):
    _store_kernel(addr, v).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def _write(buf, slot, v):
    """The entry: ``buf[slot] = v`` through a host's first-call ``flyc.compile`` and its handle after."""
    args = (buf.data_ptr() + 4 * slot, v, torch.cuda.current_stream())
    cf = getattr(store, "_cf", None)
    if cf is None:
        store._cf = flyc.compile(store, *args)
    else:
        cf(*args)


class Case(NamedTuple):
    workers: int
    wait_at: int  # the warm-up's call of ``inputs`` that waits
    stand_in: type | None  # what flyc.compile is while it waits
    compile_only: bool  # the process is in compile-only mode


# the final pass in this process; the recording pass and the load pass around the worker processes
PASSES = {
    "final": Case(1, 0, None, False),
    "record": Case(2, 0, warm_up._Recorder, False),
    "load": Case(2, 1, warm_up._HandleMaker, False),
    "compile_only_process": Case(1, 0, None, True),
}


@pytest.mark.parametrize("warm_up_pass", PASSES)
def test_other_thread_launches_during_warm_up(warm_up_pass, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    workers, wait_at, stand_in, compile_only = PASSES[warm_up_pass]
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    if compile_only:
        monkeypatch.setenv("COMPILE_ONLY", "1")
    else:
        monkeypatch.delenv("COMPILE_ONLY", raising=False)
    monkeypatch.setattr(store, "_cf", None, raising=False)
    inside, go, calls, failed = threading.Event(), threading.Event(), [], []

    def inputs(mode, n, buf, slot, v):
        if len(calls) == wait_at:
            inside.set()
            go.wait(timeout=300)
        calls.append(n)
        return (buf, 1, 100 + n), {}  # a warm-up launch would write slot 1

    name = f"tests/warm_up_threads/{warm_up_pass}"
    fn = warm_up.entry(name, mode=lambda buf, slot, v: (), sizes=lambda mode: [1], inputs=inputs)(_write)
    warm_up.set_auto(True)
    warm_up.set_workers(workers)
    buf = torch.zeros(4, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()

    def first_call():
        try:
            fn(buf, 0, 5)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001 - reported by the main thread
            failed.append(e)

    a = threading.Thread(target=first_call)
    try:
        a.start()
        assert inside.wait(timeout=600), "the warm-up never reached its waiting call"
        reached = flyc.compile
        stream = torch.cuda.current_stream()
        handle = flyc.compile(store, buf.data_ptr() + 8, 7, stream)  # a first-call compile in this thread
        store(buf.data_ptr() + 12, 8, stream)  # a direct jit launch
        torch.cuda.synchronize()
    finally:
        go.set()
        a.join(timeout=600)
        warm_up.set_auto(False)
        warm_up.set_workers(None)
        warm_up.REGISTRY.pop(name, None)
    assert not failed, failed
    if stand_in is None:
        assert not isinstance(reached, (warm_up._Recorder, warm_up._HandleMaker)), reached
    else:
        assert isinstance(reached, stand_in), reached  # the case waited in the pass it names
    assert (name, ()) in warm_up.warmed()
    # slots 2, 3: this thread's launches ran inside the warm-up; slot 0: the entry's own call ran after its warm-up;
    # slot 1: the warm-up's own calls launched nothing
    runs = not compile_only
    assert (handle is not None, buf.tolist()) == ((True, [5, 0, 7, 8]) if runs else (False, [0, 0, 0, 0]))
