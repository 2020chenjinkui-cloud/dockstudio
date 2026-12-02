"""P0a-5: library parallel watchdog, library-cleaning CLI knobs and mass conservation.

The three contracts under test are the ones the MKK4 post-mortem could not verify:

1. **Watchdog**: a single molecule whose Stage-2 conformer generation hangs must not
   stall the library.  The parent kills it at ``prep_timeout``, reaps it (no zombie,
   no orphan) and records it under ``prep_timeout`` - a bucket *separate* from
   ``prep_failed``, so a hung embed is never reported as a chemistry failure.
2. **Library cleaning is not a TCM-mode privilege**: ``--min-heavy/--max-heavy`` and
   ``--dedup inchikey`` apply to a plain (non-TCM) library too.
3. **Mass conservation** closes over the new bucket::

       n_raw - (desalt + dedup + chiral + prep_fail + prep_timeout) == n_ready

Everything here uses *real* child processes (``time.sleep`` in a forked child) and
real RDKit molecules; no watchdog test is faked with a mock scheduler, because a
mock would have passed the broken implementation this file was written to catch.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from rdkit import Chem

from dockstudio.core.orchestrator import PrepareRegistry
from dockstudio.models import PreparationError
from dockstudio.prep.library import (
    _STAGE2_FRAME_HEADER,
    DEFAULT_PREP_TIMEOUT_S,
    _decode_frame,
    _Stage2Slot,
    prepare_library,
    run_stage2_batch,
    stage2_watchdog_available,
)

pytestmark = pytest.mark.skipif(
    not (hasattr(os, "fork") and os.name == "posix"),
    reason="fork+pipe watchdog is POSIX-only; Windows falls back to the serial path",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _registry(settings) -> PrepareRegistry:
    return PrepareRegistry(settings)


def _pid_alive(pid: int) -> bool:
    """True while ``pid`` exists *and* is not a zombie (a reaped child is gone)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # pragma: no cover - not our pid
        return True
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:  # Linux
            state = fh.read().rsplit(b")", 1)[1].split()[0]
            return state != b"Z"
    except OSError:
        pass
    try:  # macOS / BSD
        out = os.popen(f"ps -o stat= -p {pid}").read().strip()
    except OSError:  # pragma: no cover - defensive
        return True
    return bool(out) and not out.startswith("Z")


def _child_pids_of(pid: int) -> list[int]:
    """Direct children of ``pid`` still present in the process table."""
    try:
        out = os.popen("ps -o pid=,ppid= -A").read()
    except OSError:  # pragma: no cover - defensive
        return []
    found: list[int] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) == pid:
            found.append(int(parts[0]))
    return found


def _no_unreaped_children() -> bool:
    """True when this process has no child left at all (alive *or* zombie).

    ``waitpid(-1, WNOHANG)`` is the authoritative "no children remain" probe,
    and is what the captain's acceptance criterion asks for.  It reaps whatever
    it finds, so it is only used once the watchdog has already returned (the
    module promises every child is reaped by then) - there is no child left for
    it to steal from another component.
    """
    try:
        os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        return True
    # Anything but "no children" means a leak: 0 = a child is still running,
    # a real pid = a child was still reapable, i.e. left behind as a zombie.
    return False


class _SleepyEmbed:
    """Stand-in for ``_stage2_embed``: chosen molecules sleep instead of embedding.

    ``sleep_smiles`` maps a canonical SMILES to the number of seconds its child
    should sleep.  Every other molecule takes the real embedding path, so a
    batch test exercises a genuine fast/slow mixture rather than an all-mock run.
    """

    def __init__(self, monkeypatch, library_module, sleep_smiles: dict[str, float]):
        self._real = library_module._stage2_embed
        self._sleep = {
            Chem.MolToSmiles(Chem.MolFromSmiles(smi)): secs for smi, secs in sleep_smiles.items()
        }
        monkeypatch.setattr(library_module, "_stage2_embed", self)

    def __call__(self, mol):
        key = Chem.MolToSmiles(mol)
        if key in self._sleep:
            time.sleep(self._sleep[key])
        return self._real(mol)


# ---------------------------------------------------------------------------
# 1. Watchdog: real sleeping child is killed, reaped, and bucketed as timeout
# ---------------------------------------------------------------------------


def test_watchdog_kills_real_sleeping_child_and_reaps_it(monkeypatch, settings) -> None:
    """A child sleeping far past ``prep_timeout`` is SIGKILLed and reaped.

    This is the regression test for the original bug: a single 108 s natural
    product froze the whole pool for 40+ minutes.  The assertion is on *wall
    clock* and on the process table, not on a mock's call log.
    """
    import dockstudio.prep.library as library_module

    _SleepyEmbed(monkeypatch, library_module, {"CCO": 120.0})
    jobs = [(Chem.MolFromSmiles("CCO"), "sleepy")]

    t0 = time.monotonic()
    results = run_stage2_batch(jobs, prep_workers=2, prep_timeout=1.0)
    elapsed = time.monotonic() - t0

    assert results == [("timeout", None)], results
    # 120 s child, 1 s budget: anything near the sleep means the watchdog failed.
    assert elapsed < 15.0, f"watchdog did not enforce prep_timeout (took {elapsed:.1f}s)"
    # Nothing of ours may survive the call - neither a running child nor a zombie.
    assert _no_unreaped_children(), "watchdog leaked a child (unreaped or still running)"


def test_watchdog_fast_jobs_still_return_real_results(monkeypatch, settings) -> None:
    """The watchdog must not turn healthy molecules into timeouts."""
    jobs = [(Chem.MolFromSmiles("CCO"), "ethanol"), (Chem.MolFromSmiles("c1ccccc1"), "benzene")]
    results = run_stage2_batch(jobs, prep_workers=2, prep_timeout=60.0)

    assert [kind for kind, _ in results] == ["ok", "ok"], results
    for kind, value in results:
        assert kind == "ok"
        mol_3d, energy, qc = value
        assert mol_3d.GetNumConformers() == 1
        assert isinstance(energy, float)
        assert qc is not None


def test_watchdog_result_order_is_input_order(monkeypatch, settings) -> None:
    """Results come back by job index even though they finish out of order.

    The slow job is scheduled *first* and finishes *last*; a scheduler that
    appended results as they arrived would swap these two ligands.
    """
    import dockstudio.prep.library as library_module

    _SleepyEmbed(monkeypatch, library_module, {"CCO": 1.0})
    jobs = [
        (Chem.MolFromSmiles("CCO"), "slow-first"),
        (Chem.MolFromSmiles("c1ccccc1"), "fast-second"),
    ]
    results = run_stage2_batch(jobs, prep_workers=2, prep_timeout=60.0)

    assert [kind for kind, _ in results] == ["ok", "ok"]
    slow_mol, _, _ = results[0][1]
    fast_mol, _, _ = results[1][1]
    # Ethanol (CCO, 3 heavy atoms incl. the O) vs benzene (6): order was preserved.
    assert slow_mol.GetNumHeavyAtoms() == 3
    assert fast_mol.GetNumHeavyAtoms() == 6


def test_watchdog_mixed_batch_isolates_only_the_hung_molecule(monkeypatch, settings) -> None:
    """One hung molecule must not take its healthy neighbours down with it."""
    import dockstudio.prep.library as library_module

    _SleepyEmbed(monkeypatch, library_module, {"CCO": 120.0})
    jobs = [
        (Chem.MolFromSmiles("CCO"), "hung"),
        (Chem.MolFromSmiles("c1ccccc1"), "benzene"),
        (Chem.MolFromSmiles("CC(=O)O"), "acetic"),
    ]
    t0 = time.monotonic()
    results = run_stage2_batch(jobs, prep_workers=2, prep_timeout=1.0)
    elapsed = time.monotonic() - t0

    assert [kind for kind, _ in results] == ["timeout", "ok", "ok"], results
    assert elapsed < 20.0, f"a hung molecule blocked the batch for {elapsed:.1f}s"


def test_watchdog_is_off_for_serial_mode(monkeypatch, settings) -> None:
    """``prep_workers <= 1`` keeps the historical serial path (documented no timeout)."""
    assert stage2_watchdog_available(1) is False
    assert stage2_watchdog_available(4) is True

    jobs = [(Chem.MolFromSmiles("CCO"), "ethanol")]
    results = run_stage2_batch(jobs, prep_workers=1, prep_timeout=0.001)
    # Serial path ignores the deadline entirely: the molecule still prepares.
    assert results[0][0] == "ok", results


def test_watchdog_zero_timeout_disables_deadline(monkeypatch, settings) -> None:
    """``prep_timeout <= 0`` means "no deadline", never "kill everything now"."""
    jobs = [(Chem.MolFromSmiles("CCO"), "ethanol")]
    results = run_stage2_batch(jobs, prep_workers=2, prep_timeout=0.0)
    assert results[0][0] == "ok", results


def test_child_crash_without_result_is_an_error_not_a_hang(monkeypatch, settings) -> None:
    """A child that dies without writing a frame must be reported, not waited on."""
    import dockstudio.prep.library as library_module

    def crash(mol):  # pragma: no cover - runs in the child
        os._exit(3)

    monkeypatch.setattr(library_module, "_stage2_embed", crash)
    jobs = [(Chem.MolFromSmiles("CCO"), "crasher")]

    t0 = time.monotonic()
    results = run_stage2_batch(jobs, prep_workers=2, prep_timeout=30.0)
    elapsed = time.monotonic() - t0

    kind, value = results[0]
    assert kind == "error", results
    assert "without a complete result" in value
    assert elapsed < 10.0, "a crashed child was waited on instead of detected via EOF"


def test_partial_frame_is_not_mistaken_for_a_result(monkeypatch, settings) -> None:
    """A truncated frame must decode to ``None`` (still running), never to a value.

    The original implementation called ``Connection.recv_bytes()`` after ``wait()``
    said "readable"; on a partial frame that call blocks forever, which disables
    the watchdog exactly when it is needed.  ``_decode_frame`` must instead report
    "incomplete" so the deadline branch can fire.
    """
    slot = _Stage2Slot(0, pid=999999, read_fd=-1, deadline=None, label="partial")
    slot.buf += _STAGE2_FRAME_HEADER.pack(100) + b"x" * 10  # header promises 100
    assert _decode_frame(slot) is None, "a 10-of-100-byte frame was treated as complete"

    slot.buf += b"y" * 90  # now complete
    kind, _value = _decode_frame(slot)
    assert kind == "error", "garbage payload must decode to an error, not to ok"


def test_eof_without_frame_is_reported_as_error() -> None:
    """EOF with an empty buffer means the child died: that is an error, not a hang."""
    slot = _Stage2Slot(0, pid=999999, read_fd=-1, deadline=None, label="eof")
    slot.eof = True
    kind, value = _decode_frame(slot)
    assert kind == "error"
    assert "0 byte(s)" in value


def test_implausible_frame_length_is_rejected() -> None:
    """A corrupt length header must not make the parent allocate gigabytes."""
    slot = _Stage2Slot(0, pid=999999, read_fd=-1, deadline=None, label="bogus")
    slot.buf += _STAGE2_FRAME_HEADER.pack(10**12)
    kind, value = _decode_frame(slot)
    assert kind == "error"
    assert "implausible" in value


def test_real_partial_frame_child_is_killed_at_the_deadline(monkeypatch) -> None:
    """End-to-end: a child that writes HALF a frame then hangs is killed on time.

    This is the integration regression for the defect the unit test above can
    only approximate.  The original watchdog called
    ``multiprocessing.Connection.recv_bytes()`` after ``wait()`` reported the
    pipe readable; ``recv_bytes`` waits for the *whole* frame, so a child that
    wrote half a pickle and then hung blocked the parent **past its deadline**
    and the watchdog never fired (measured: >5 s on a 0.2 s budget, i.e. the
    parent was wedged indefinitely - the exact "one molecule freezes the pool"
    failure P0a-5 exists to prevent).

    The fix (raw ``os.pipe`` + non-blocking ``os.read`` + explicit 8-byte length
    header) must instead:
      1. treat the half frame as *incomplete*, not as a result,
      2. SIGKILL the child when ``prep_timeout`` expires,
      3. reap it, leaving no child behind at all.

    The child is a **real forked process** whose ``_write_frame`` is patched
    (children inherit the parent's module state through ``fork``), so this
    exercises ``_fork_stage2`` -> ``_stage2_child`` -> ``_drain_slot`` ->
    ``_decode_frame`` -> deadline branch -> ``_Stage2Slot.kill`` exactly as
    production does.  Only the payload size is sabotaged.
    """
    import dockstudio.prep.library as library_module

    # 1 MiB declared, 64 bytes actually written: the header promises far more
    # than the child ever sends, so the frame stays permanently incomplete.
    declared, actually_written = 1024 * 1024, 64

    def truncated_write(fd: int, blob: bytes) -> None:  # runs inside the child
        os.write(fd, _STAGE2_FRAME_HEADER.pack(declared))
        os.write(fd, blob[:actually_written])
        time.sleep(300)  # never finishes the frame, never exits
        os._exit(0)  # pragma: no cover - the watchdog must get there first

    monkeypatch.setattr(library_module, "_write_frame", truncated_write)
    jobs = [(Chem.MolFromSmiles("CCO"), "half-frame")]

    t0 = time.monotonic()
    results = run_stage2_batch(jobs, prep_workers=2, prep_timeout=1.0)
    elapsed = time.monotonic() - t0

    # 1. The half frame is a timeout, never a result and never an error bucket.
    assert results == [("timeout", None)], (
        f"a partial frame was not reported as a timeout: {results}"
    )
    # 2. The deadline was enforced, not merely eventually noticed.  300 s child,
    #    1 s budget: the old recv_bytes() path never returned at all.
    assert elapsed < 15.0, (
        f"watchdog did not enforce prep_timeout on a partial frame (took {elapsed:.1f}s); "
        "this is the recv_bytes() hang regression"
    )
    # 3. The child was killed AND reaped: no live child, no zombie, no orphan.
    assert _no_unreaped_children(), "partial-frame child was left unreaped"


# ---------------------------------------------------------------------------
# 2. prep_timeout is its own bucket, and the library still conserves mass
# ---------------------------------------------------------------------------


def test_prepare_library_counts_timeout_separately_from_prep_failure(
    monkeypatch, settings
) -> None:
    """A watchdog kill lands in ``n_prep_timeout``, never in ``n_prep_fail``.

    Both entries are losses, so the funnel closes either way - but the *reason*
    must stay distinguishable, which is the whole point of the new bucket.
    """
    import dockstudio.prep.library as library_module

    _SleepyEmbed(monkeypatch, library_module, {"CCO": 120.0})
    content = b"CCO hangs\nc1ccccc1 benzene\n"
    lib = prepare_library(
        content,
        "mixed.smi",
        _registry(settings),
        prep_workers=2,
        prep_timeout=1.0,
    )

    assert lib.n_raw == 2
    assert lib.n_prep_timeout == 1, (lib.n_prep_timeout, lib.n_prep_fail)
    assert lib.n_prep_fail == 0, "a timeout was misreported as a preparation failure"
    assert lib.n_ready == 1
    assert lib.n_raw - lib.n_prep_timeout - lib.n_dedup - lib.n_desalt_fail == lib.n_ready

    timed_out = [f for f in lib.failed if f.get("bucket") == "prep_timeout"]
    assert len(timed_out) == 1
    assert "prep_timeout" in timed_out[0]["reason"]
    assert timed_out[0]["index"] == 0

    # The funnel row must exist so /verify can sum it (see the CLI/verify report).
    funnel = dict(
        line.split(",") for line in (Path(lib.path) / "funnel.csv").read_text().strip().splitlines()
    )
    assert int(funnel["prep_timeout"]) == 1
    assert int(funnel["prep_failed"]) == 0
    assert int(funnel["raw"]) == 2
    assert int(funnel["docked_success"]) == 1

    manifest = lib.manifest
    assert manifest["prep_timeout"] == 1
    assert manifest["prep_workers"] == 2
    assert manifest["prep_timeout_seconds"] == 1.0
    assert manifest["stage2_watchdog"] is True


def test_parallel_and_serial_paths_agree_on_the_same_library(settings) -> None:
    """Mass conservation and the ready set must not depend on ``prep_workers``.

    Parallelism is an optimisation; if it changes *which* molecules survive, the
    funnel numbers stop being comparable between runs.
    """
    content = (
        b"CCO ethanol\n"
        b"CC(=O)O acetic_acid\n"
        b"c1ccccc1 benzene\n"
        b"CC(=O)O acetic_acid_duplicate\n"
        b"not_a_smiles((( broken\n"
    )
    registry = _registry(settings)
    serial = prepare_library(content, "lib.smi", registry, prep_workers=1)
    parallel = prepare_library(content, "lib.smi", registry, prep_workers=4, prep_timeout=60.0)

    for lib in (serial, parallel):
        total = (
            lib.n_desalt_fail + lib.n_dedup + lib.n_chiral_fail + lib.n_prep_fail
            + lib.n_prep_timeout
        )
        assert lib.n_raw - total == lib.n_ready, (
            f"mass conservation broken: raw={lib.n_raw} losses={total} ready={lib.n_ready}"
        )

    assert parallel.n_raw == serial.n_raw
    assert parallel.n_ready == serial.n_ready
    assert parallel.n_dedup == serial.n_dedup
    assert parallel.n_desalt_fail == serial.n_desalt_fail
    assert parallel.n_prep_fail == serial.n_prep_fail == 0
    assert parallel.n_prep_timeout == serial.n_prep_timeout == 0
    # Same chemistry, in the same input order.
    assert [registry.ligands[i].smiles for i in parallel.ligand_ids] == [
        registry.ligands[i].smiles for i in serial.ligand_ids
    ]


def test_mass_conservation_invariant_is_not_a_stripped_assert(monkeypatch, settings) -> None:
    """The invariant must raise a real error, not an ``assert`` (``python -O`` strips those)."""
    import inspect

    import dockstudio.prep.library as library_module

    source = inspect.getsource(library_module.prepare_library)
    assert "raise PreparationError" in source
    assert "assert n_raw" not in source, "mass-conservation guard is an assert (stripped by -O)"


# ---------------------------------------------------------------------------
# 3. Library cleaning: min/max heavy and dedup are NOT TCM-only
# ---------------------------------------------------------------------------


def test_dedup_runs_without_tcm_mode(settings) -> None:
    """``dedup="inchikey"`` must collapse duplicates on a plain library.

    Before P0a-5 dedup lived inside ``if tcm_mode:``, so a non-TCM run silently
    prepared (and docked) the same molecule twice.
    """
    content = b"CCO ethanol_a\nCCO ethanol_b\nc1ccccc1 benzene\n"
    lib = prepare_library(content, "dup.smi", _registry(settings), tcm_mode=False)

    assert lib.n_raw == 3
    assert lib.n_dedup == 1, "non-TCM library did not deduplicate identical InChIKeys"
    assert lib.n_ready == 2
    key = Chem.MolToInchiKey(Chem.MolFromSmiles("CCO"))
    assert lib.source_herbs[key] == ["ethanol_a", "ethanol_b"]
    assert lib.n_raw - lib.n_dedup == lib.n_ready


def test_dedup_none_keeps_duplicates(settings) -> None:
    """``--dedup none`` is an explicit opt-out, and the books still close."""
    content = b"CCO ethanol_a\nCCO ethanol_b\n"
    lib = prepare_library(content, "dup.smi", _registry(settings), dedup="none")

    assert lib.n_raw == 2
    assert lib.n_dedup == 0
    assert lib.n_ready == 2
    assert lib.source_herbs == {}
    assert lib.manifest["dedup_mode"] == "none"
    assert lib.manifest["dedup"] == 0, "dedup count was overwritten by the dedup policy"


def test_dedup_rejects_unknown_policy(settings) -> None:
    """A typo must fail loudly instead of silently preparing the whole library."""
    with pytest.raises(PreparationError, match="dedup"):
        prepare_library(b"CCO e\n", "x.smi", _registry(settings), dedup="inchikey2")


def test_min_max_heavy_apply_without_tcm_mode(settings) -> None:
    """``min_heavy`` / ``max_heavy`` bound the size filter on a plain library."""
    chain = "C" * 30  # C30 alkane: 30 heavy atoms, well inside the default 3..120
    content = f"CCO ethanol\nc1ccccc1 benzene\n{chain} triacontane\n".encode()

    strict = prepare_library(
        content, "size.smi", _registry(settings), tcm_mode=False, min_heavy=5, max_heavy=10
    )
    # Ethanol (3 heavy) is under the floor, benzene (6) passes, the C30 chain is over.
    assert strict.n_raw == 3
    assert strict.n_desalt_fail == 2, (strict.n_desalt_fail, strict.failed)
    assert strict.n_ready == 1
    reasons = " ".join(f["reason"] for f in strict.failed)
    assert "重原子数超出范围 [5, 10]" in reasons

    # The same library passes untouched under the documented default bounds.
    loose = prepare_library(
        content, "size.smi", _registry(settings), tcm_mode=False, min_heavy=3, max_heavy=120
    )
    assert loose.n_ready == 3, loose.failed
    assert loose.n_desalt_fail == 0


def test_cleaning_knobs_are_recorded_in_the_manifest(settings) -> None:
    """The delivered manifest must state the filters that produced it."""
    lib = prepare_library(
        b"CCO ethanol\nc1ccccc1 benzene\n",
        "knobs.smi",
        _registry(settings),
        min_heavy=1,
        max_heavy=50,
        dedup="inchikey",
        prep_workers=3,
        prep_timeout=12.5,
    )
    manifest = lib.manifest
    assert manifest["min_heavy"] == 1
    assert manifest["max_heavy"] == 50
    assert manifest["dedup_mode"] == "inchikey"
    assert manifest["prep_workers"] == 3
    assert manifest["prep_timeout_seconds"] == 12.5
    assert manifest["stage2_watchdog"] is True

    # library.json / library_manifest.json carry the same knobs for downstream audit.
    import json

    persisted = json.loads((Path(lib.path) / "library_manifest.json").read_text(encoding="utf-8"))
    assert persisted["dedup_mode"] == "inchikey"
    assert persisted["prep_workers"] == 3
    assert persisted["n_prep_timeout"] == lib.n_prep_timeout


def test_default_timeout_constant_matches_the_documented_60s() -> None:
    """``--prep-timeout`` default is 60 s (plan P0a-5); the API constant must agree."""
    assert DEFAULT_PREP_TIMEOUT_S == 60.0
