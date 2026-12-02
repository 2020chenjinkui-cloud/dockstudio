"""Ligand library preparation: bulk .sdf / .smi / .csv ingestion with TCM dual-track and strict conservation."""

from __future__ import annotations

import csv
import io
import json
import os
import pickle
import signal
import struct
import time
import uuid
from collections.abc import Iterator, Sequence
from multiprocessing.connection import wait as mp_wait
from pathlib import Path
from typing import Any

from rdkit import Chem

from ..core.orchestrator import PrepareRegistry
from ..logging import get_logger
from ..models import PreparationError, PreparedLibrary, PreparedLigand
from .ligand import _write_ligand
from .macrocycle import DEFAULT_MACROCYCLE_MODE, normalize_macrocycle_mode
from .tcm import (
    _protonation_plan,
    deglycosylate_tcm_mol,
    desalt_and_filter,
    enumerate_stereoisomers_tcm,
    generate_conformers_and_min_energy,
    scan_pains_and_tcm_alerts,
    standardize_tautomer_and_charge,
    validate_physiological_ph,
)

log = get_logger("prep.library")

MAX_LIBRARY_SIZE = 50_000

#: Default per-molecule wall-clock budget for Stage 2 (3D embedding + PAINS scan).
#: Overridable through ``prepare_library(prep_timeout=...)`` / the
#: ``DOCKSTUDIO_PREP_TIMEOUT`` environment variable (CLI fallback).
DEFAULT_PREP_TIMEOUT_S = 60.0

#: Physiological pH used for the protonation model (P0b-7).  ``7.4`` is the
#: documented default because the reference run this project is compared against
#: docks the pH 7.4 ionised form (plan §P0b-7: "rhein-8-glc /
#: Sodium 17β-estradiol 17-glucosiduronate 以 -COO⁻ 对接").  Pass ``None`` to
#: keep the neutral standard state (the pre-P0b-7 behaviour, ``--no-ph-correction``).
DEFAULT_PHYSIOLOGICAL_PH: float | None = 7.4

#: Chiral QC gate (Task Fix 1): more than this many undefined stereocentres means the
#: molecule cannot be represented faithfully and is counted as ``n_chiral_fail``.
MAX_UNSPECIFIED_STEREO_CENTERS = 3
MAX_STEREO_ISOMERS = 4


def _unassigned_centers_confined_to_aliphatic_ring(mol: Chem.Mol) -> bool:
    """True when every undefined stereocentre sits on an isolated aliphatic monocycle.

    Natural sugars / cyclitols (and the oligosaccharide chains built from them) carry a
    well-defined absolute configuration that a 2D SMILES frequently omits; enumerating
    2**n ring stereoisomers is meaningless there, so such an entry keeps a representative
    isomer instead of being rejected by the chiral QC gate.

    Every undefined centre must be a ring atom of at least one *isolated* aliphatic
    monocycle.  Acyclic polyols (``CC(O)C(O)C(O)C(O)C``), fused/bridged polycycles and
    mixed chain/ring ambiguities are still rejected as ``n_chiral_fail``.
    """
    try:
        centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    except Exception:  # pragma: no cover - defensive
        return False
    unassigned = [idx for idx, tag in centers if tag == "?"]
    if not unassigned:
        return True
    try:
        Chem.FastFindRings(mol)
        ring_info = mol.GetRingInfo()
        atom_rings = [tuple(r) for r in ring_info.AtomRings()]
    except Exception:  # pragma: no cover - defensive
        return False

    ring_membership: dict[int, int] = {}
    for ring in atom_rings:
        for atom_idx in ring:
            ring_membership[atom_idx] = ring_membership.get(atom_idx, 0) + 1

    def _is_isolated_aliphatic_ring(ring: tuple[int, ...]) -> bool:
        if any(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            return False
        for i in range(len(ring)):
            bond = mol.GetBondBetweenAtoms(ring[i], ring[(i + 1) % len(ring)])
            if bond is None or ring_info.NumBondRings(bond.GetIdx()) > 1:
                return False  # fused / bridged
        # spiro / bridgehead
        return not any(ring_membership.get(i, 0) > 1 for i in ring)

    for atom_idx in unassigned:
        host_rings = [r for r in atom_rings if atom_idx in r]
        if not host_rings:
            return False  # acyclic stereocentre -> real ambiguity
        if not any(_is_isolated_aliphatic_ring(r) for r in host_rings):
            return False
    return True


def _iter_sdf(content: str) -> Iterator[tuple[int, str, str | None]]:
    """Yield (index, mol_block, name) splitting a multi-molecule SDF on $$$$."""
    blocks = content.split("$$$$")
    for i, block in enumerate(blocks):
        block = block.strip()
        if not block:
            continue
        name = block.splitlines()[0].strip() or None
        yield i, block + "\n$$$$\n", name


def _iter_smi(content: str) -> Iterator[tuple[int, str, str | None]]:
    """Yield (index, smiles, name) from .smi lines: 'SMILES [name]'."""
    for i, line in enumerate(content.splitlines()):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        yield i, parts[0], (parts[1].strip() or None if len(parts) > 1 else None)


def _iter_csv(content: str) -> Iterator[tuple[int, str, str | None]]:
    """Yield (index, smiles, name) from CSV with a smiles column (case-insens.)."""
    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames:
        raise PreparationError("CSV 文件缺少表头。")
    smiles_col = next((c for c in reader.fieldnames if c.strip().lower() == "smiles"), None)
    if smiles_col is None:
        raise PreparationError(f"CSV 缺少 smiles 列（现有列: {', '.join(reader.fieldnames)}）。")
    name_col = next(
        (c for c in reader.fieldnames if c.strip().lower() in ("name", "title", "id")), None
    )
    for i, row in enumerate(reader):
        smiles = (row.get(smiles_col) or "").strip()
        if not smiles:
            continue
        yield i, smiles, ((row.get(name_col) or "").strip() or None if name_col else None)


# ---------------------------------------------------------------------------
# Stage 2 (3D embedding + PAINS scan) with a per-molecule watchdog (P0a-5)
# ---------------------------------------------------------------------------
#
# ``generate_conformers_and_min_energy`` is the only unbounded step of library
# preparation: a flexible macrocycle or a glycoside can keep ETKDG's
# random-coordinate pass busy for hours, and in the serial loop that single
# molecule stalls the whole library.  The lab-validated remedy is the fork+pipe
# "1 task per slot" watchdog merged here:
#
# * Stage 2 is *pure CPU work* on an in-memory Mol - no files, no registry, no
#   logging - so it can run in a forked child whose only channel back is a pipe.
# * The parent keeps ``prep_workers`` slots, each running one forked child at a
#   time, and enforces ``prep_timeout`` per molecule.  A child that misses its
#   deadline is SIGKILLed and reaped; the molecule is recorded under the
#   ``prep_timeout`` bucket (never under ``prep_failed``, which stays "3D
#   embedding / PDBQT *error*").
# * Everything that touches disk or the registry (``_write_ligand``) stays in
#   the parent, in input order, so ``ligand_ids`` / ``failed`` / the funnel are
#   byte-for-byte as deterministic as the serial path.
#
# Why the pipe protocol is hand-rolled instead of ``multiprocessing.Connection``
# ---------------------------------------------------------------------------
# A watchdog whose own read can block is not a watchdog.  ``Connection.
# recv_bytes()`` blocks until the *whole* framed message arrives, so a child
# that writes half a pickle and then hangs would wedge the parent forever -
# exactly the failure mode this code exists to prevent (reproduced: parent
# blocked >3 s past a 0.2 s deadline on a 10-of-100-byte partial frame).  The
# parent therefore uses a raw ``os.pipe`` with a non-blocking read end and its
# own 8-byte length header: every ``os.read`` is non-blocking, the deadline is
# re-checked between reads, and a partially written frame is simply
# "incomplete" until the deadline fires.  ``os.waitpid(pid, WNOHANG)`` is used
# for reaping so the parent never blocks on a child that sent a result and then
# kept running.
#
# ``prep_workers <= 1`` keeps the historical in-process serial path (no fork,
# no timeout) so the Python API default is unchanged; on platforms without
# ``fork`` (Windows) the same serial path is used and the manifest records that
# the watchdog was *not* enforced, so no report can claim protection it never had.
#
# Fork safety (what the child may touch)
# --------------------------------------
# CPython 3.12 warns when ``fork()`` is called from a multi-threaded process,
# and the warning is justified: the child only inherits the *calling* thread, so
# any lock held by another thread at fork time stays locked forever.  That is why
# the child body (``_stage2_child``) is deliberately the smallest possible
# surface: ``generate_conformers_and_min_energy`` + ``scan_pains_and_tcm_alerts``
# (pure RDKit, no files, no registry, no logging, no ``logging`` handler locks -
# ``logging`` installs its own ``os.register_at_fork`` re-init, and this module
# never logs from the child), one ``os.write`` to a raw fd, then ``os._exit``.
# It never allocates through the parent's thread pool and never calls back into
# the registry.  A molecule that still deadlocks is caught by ``prep_timeout``
# and killed, which is the whole point of the watchdog.

#: 8-byte big-endian payload length prefix of the child->parent frame.
_STAGE2_FRAME_HEADER = struct.Struct("!Q")

#: Sanity cap on a single Stage-2 frame (a Mol + QC profile is a few MB at most).
_STAGE2_MAX_FRAME_BYTES = 512 * 1024 * 1024


def _stage2_embed(mol: Chem.Mol) -> tuple[Chem.Mol, float, Any]:
    """Stage 2 work unit: ETKDG conformer + MMFF94s minimum + PAINS/TCM scan.

    Runs inside the forked child; must stay free of I/O, logging and registry
    access (the child reports only through its pipe).
    """
    mol_3d, min_energy = generate_conformers_and_min_energy(mol)
    return mol_3d, float(min_energy), scan_pains_and_tcm_alerts(mol)


def _write_frame(fd: int, blob: bytes) -> None:
    """Write ``header + blob`` to ``fd``, tolerating short writes and EINTR."""
    frame = _STAGE2_FRAME_HEADER.pack(len(blob)) + blob
    view = memoryview(frame)
    while view:
        try:
            written = os.write(fd, view)
        except InterruptedError:  # pragma: no cover - signal race
            continue
        if written <= 0:  # pragma: no cover - defensive
            raise OSError("short write on Stage-2 pipe")
        view = view[written:]


def _stage2_child(mol: Chem.Mol, write_fd: int) -> None:  # pragma: no cover - child body
    """Child side of the fork+pipe watchdog: compute, write one frame, ``_exit``."""
    try:
        payload: tuple[str, Any] = ("ok", _stage2_embed(mol))
    except BaseException as exc:  # report every failure to the parent, never crash it
        payload = ("error", f"{type(exc).__name__}: {exc}")
    try:
        _write_frame(write_fd, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    except BaseException:
        pass
    finally:
        try:
            os.close(write_fd)
        except BaseException:
            pass
    # ``_exit`` (not ``sys.exit``) so the child never runs parent atexit hooks,
    # flushes inherited buffers twice, or unwinds the parent's logging handlers.
    os._exit(0)


class _Stage2Slot:
    """One watchdog slot: a forked child, its pipe, its deadline and its buffer."""

    __slots__ = ("buf", "deadline", "eof", "job_idx", "label", "pid", "read_fd", "reaped")

    def __init__(self, job_idx: int, pid: int, read_fd: int, deadline: float | None, label: str):
        self.job_idx = job_idx
        self.pid = pid
        self.read_fd = read_fd
        self.deadline = deadline
        self.label = label
        self.buf = bytearray()
        self.eof = False
        self.reaped = False

    def reap(self, *, block: bool) -> bool:
        """Reap the child.  ``block=True`` only after SIGKILL (bounded wait).

        Returns True when the child has been reaped (now or earlier).
        """
        if self.reaped:
            return True
        try:
            pid, _status = os.waitpid(self.pid, 0 if block else os.WNOHANG)
        except ChildProcessError:  # already reaped elsewhere
            self.reaped = True
            return True
        if pid == 0:
            return False
        self.reaped = True
        return True

    def close(self) -> None:
        """Close the read end once (``-1`` marks it already closed)."""
        fd, self.read_fd = self.read_fd, -1
        if fd < 0:
            return
        try:
            os.close(fd)
        except OSError:
            pass

    def kill(self) -> None:
        """SIGKILL + bounded reap + close.  Idempotent."""
        if not self.reaped:
            try:
                os.kill(self.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            self.reap(block=True)
        self.close()


def _fork_stage2(mol: Chem.Mol, inherited_fds: Sequence[int] = ()) -> tuple[int, int]:
    """Fork one child running ``_stage2_embed(mol)``; return ``(pid, read_fd)``.

    ``inherited_fds`` are the *other* live slots' read ends.  They are closed in
    the child so a long-lived child cannot keep a sibling's pipe (or an unrelated
    descriptor) open, which is the classic fork+pipe leak that makes a dead child
    look alive forever.
    """
    read_fd, write_fd = os.pipe()
    try:
        os.set_blocking(read_fd, False)
    except OSError:  # pragma: no cover - platform without set_blocking
        pass
    pid = os.fork()
    if pid == 0:  # pragma: no cover - child branch
        for fd in (read_fd, *inherited_fds):
            try:
                os.close(fd)
            except OSError:
                pass
        _stage2_child(mol, write_fd)  # never returns
    try:
        os.close(write_fd)
    except OSError:  # pragma: no cover - defensive
        pass
    return pid, read_fd


def _decode_frame(slot: _Stage2Slot) -> tuple[str, Any] | None:
    """Return the child's outcome, or ``None`` while the frame is still incomplete."""
    if len(slot.buf) >= _STAGE2_FRAME_HEADER.size:
        (length,) = _STAGE2_FRAME_HEADER.unpack_from(slot.buf, 0)
        if length > _STAGE2_MAX_FRAME_BYTES:
            return (
                "error",
                (
                    f"Stage-2 child sent an implausible {length}-byte frame "
                    "(corrupt or truncated write)"
                ),
            )
        end = _STAGE2_FRAME_HEADER.size + length
        if len(slot.buf) >= end:
            blob = bytes(slot.buf[_STAGE2_FRAME_HEADER.size : end])
            try:
                kind, value = pickle.loads(blob)
            except Exception as exc:
                return (
                    "error",
                    f"Stage-2 result could not be unpickled ({type(exc).__name__}: {exc})",
                )
            if kind not in ("ok", "error"):  # pragma: no cover - defensive
                return "error", f"Stage-2 child reported unknown status {kind!r}"
            return kind, value
    if slot.eof:
        # Child exited (or closed its pipe) without a complete frame: segfault,
        # OOM-kill, crash inside RDKit C++, or a truncated write.
        return (
            "error",
            (f"Stage-2 child exited without a complete result ({len(slot.buf)} byte(s) received)"),
        )
    return None


def _drain_slot(slot: _Stage2Slot) -> tuple[str, Any] | None:
    """Non-blocking drain of a slot's pipe; ``None`` means 'still running'."""
    while slot.read_fd >= 0:
        try:
            chunk = os.read(slot.read_fd, 1 << 16)
        except (BlockingIOError, InterruptedError):
            break
        except OSError:  # EIO / EBADF: treat as EOF
            slot.eof = True
            break
        if not chunk:
            slot.eof = True
            break
        slot.buf += chunk
    return _decode_frame(slot)


#: Total time to wait for a child that already delivered its frame to exit.
_STAGE2_EXIT_GRACE_S = 0.05
_STAGE2_EXIT_POLL_S = 0.005


def _reap_soon(slot: _Stage2Slot) -> bool:
    """Reap a child that has just delivered its result, within a small grace window."""
    deadline = time.monotonic() + _STAGE2_EXIT_GRACE_S
    while True:
        if slot.reap(block=False):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_STAGE2_EXIT_POLL_S)


def _fork_available() -> bool:
    return hasattr(os, "fork") and os.name == "posix"


def stage2_watchdog_available(prep_workers: int) -> bool:
    """True when Stage 2 will actually run under a fork+timeout watchdog."""
    return _fork_available() and max(1, int(prep_workers or 1)) > 1


def _stamp_ph_provenance(qc_profile: Any, plan: dict[str, Any]) -> None:
    """Copy the entry's pH provenance onto a ligand's ``qc_profile`` (P0b-7).

    Every derivative (original / aglycone / stereoisomer) carries the same pH
    context as the entry it came from, so the delivered ``library.json`` states
    *which* protonation model produced the coordinates - not just that "some"
    model ran.
    """
    qc_profile.physiological_ph = plan.get("physiological_ph")
    qc_profile.net_charge = int(plan.get("net_charge") or 0)
    qc_profile.protonation_changes = [dict(c) for c in (plan.get("protonation_changes") or [])]


def run_stage2_batch(
    jobs: list[tuple[Chem.Mol, str]],
    prep_workers: int,
    prep_timeout: float,
) -> list[tuple[str, Any]]:
    """Run Stage 2 for every ``(mol, label)`` with the fork+pipe watchdog.

    Returns one ``(kind, value)`` per job, in *input order*: ``("ok", (mol_3d,
    min_energy, qc_profile))``, ``("error", message)`` or ``("timeout", None)``.
    Results are consumed as they arrive (``imap_unordered`` semantics) but stored
    by job index, so the accounting pass stays deterministic.

    ``prep_workers <= 1`` (or no ``fork`` on this platform) falls back to the
    in-process serial path - identical to the pre-P0a-5 behaviour, no timeout.
    ``prep_timeout <= 0`` disables the deadline (documented, logged).
    """
    n = len(jobs)
    results: list[tuple[str, Any]] = [("error", "Stage 2 job was never scheduled")] * n
    if n == 0:
        return results
    workers = max(1, int(prep_workers or 1))
    if workers <= 1 or not _fork_available():
        if workers > 1:
            log.warning(
                "prep_workers=%d ignored: fork is unavailable on this platform; "
                "Stage 2 runs serially WITHOUT a per-molecule timeout",
                workers,
            )
        for idx, (mol, label) in enumerate(jobs):
            try:
                results[idx] = ("ok", _stage2_embed(mol))
            except Exception as exc:
                results[idx] = ("error", f"{type(exc).__name__}: {exc}")
                log.warning("Stage 2 failed for %s: %s", label, exc)
        return results

    raw_timeout = float(prep_timeout)
    if raw_timeout <= 0:
        log.warning(
            "prep_timeout=%.1fs disables the Stage-2 watchdog; a hung conformer "
            "generation will block the whole library",
            raw_timeout,
        )
    timeout: float | None = raw_timeout if raw_timeout > 0 else None

    slots: list[_Stage2Slot] = []
    next_idx = 0
    n_timeout = 0
    n_fork_fallback = 0
    try:
        while next_idx < n or slots:
            # Fill free slots (fork only; the child branch never returns).
            while next_idx < n and len(slots) < workers:
                mol, label = jobs[next_idx]
                try:
                    pid, read_fd = _fork_stage2(mol, tuple(s.read_fd for s in slots))
                except OSError as exc:  # fork() itself failed (ulimit, memory)
                    n_fork_fallback += 1
                    log.error(
                        "fork failed for %s: %s; running this molecule in-process "
                        "(no timeout for it)",
                        label,
                        exc,
                    )
                    try:
                        results[next_idx] = ("ok", _stage2_embed(mol))
                    except Exception as inner:
                        results[next_idx] = ("error", f"{type(inner).__name__}: {inner}")
                    next_idx += 1
                    continue
                deadline = None if timeout is None else time.monotonic() + timeout
                slots.append(_Stage2Slot(next_idx, pid, read_fd, deadline, label))
                next_idx += 1
            if not slots:
                break

            # Wait until a pipe is readable or the earliest deadline expires.
            deadlines = [s.deadline for s in slots if s.deadline is not None]
            if deadlines:
                wait_for = max(0.0, min(deadlines) - time.monotonic())
            else:
                wait_for = None
            mp_wait([s.read_fd for s in slots], timeout=wait_for)

            still: list[_Stage2Slot] = []
            now = time.monotonic()
            for s in slots:
                outcome = _drain_slot(s)
                if outcome is not None:
                    kind, value = outcome
                    results[s.job_idx] = (kind, value)
                    # The child normally calls ``os._exit`` right after writing
                    # its frame, so give it a moment to become reapable.  Never
                    # block: a child that sent a frame and then hung would
                    # otherwise wedge the parent, so it is SIGKILLed instead.
                    if not _reap_soon(s):
                        log.warning(
                            "Stage-2 child %d sent its result but kept running; killed to "
                            "keep slot accounting exact",
                            s.pid,
                        )
                        s.kill()
                    s.close()
                    continue
                if s.deadline is not None and now >= s.deadline:
                    log.warning(
                        "Stage 2 watchdog: %s exceeded prep_timeout=%.1fs; child %d killed",
                        s.label,
                        timeout or 0.0,
                        s.pid,
                    )
                    s.kill()
                    results[s.job_idx] = ("timeout", None)
                    n_timeout += 1
                    continue
                still.append(s)
            slots = still
    finally:
        # Never leave orphans (or zombies) behind if the parent is interrupted
        # (Ctrl-C, SystemExit, an exception in the loop above).
        for s in slots:
            s.kill()
        slots = []
    if n_timeout:
        log.warning(
            "Stage 2 watchdog killed %d molecule(s) after prep_timeout=%.1fs (recorded as "
            "prep_timeout, separate from prep_failed)",
            n_timeout,
            timeout or 0.0,
        )
    if n_fork_fallback:
        log.warning(
            "%d molecule(s) could not be forked and ran in-process without a timeout",
            n_fork_fallback,
        )
    return results


def prepare_library(
    content: bytes,
    filename: str,
    registry: PrepareRegistry,
    name: str | None = None,
    tcm_mode: bool = False,
    min_heavy: int = 3,
    max_heavy: int = 120,
    enumerate_stereo: bool = False,
    prep_workers: int = 1,
    prep_timeout: float = DEFAULT_PREP_TIMEOUT_S,
    dedup: str = "inchikey",
    physiological_ph: float | None = DEFAULT_PHYSIOLOGICAL_PH,
    macrocycle_mode: str = DEFAULT_MACROCYCLE_MODE,
) -> PreparedLibrary:
    """Parse a .sdf/.smi/.csv upload and prepare every entry.

    Maintains strict mass conservation:
        N_raw - (N_desalt_fail + N_dedup + N_chiral_fail + N_prep_fail
                 + N_prep_timeout) = N_ready

    In TCM dual-track mode (tcm_mode=True):
    - Tautomer/charge standardisation runs **before** InChIKey deduplication, so keto/
      enol and charge-variant forms collapse onto one canonical entry.
    - Canonical InChIKey deduplication with source_herbs tracking.
    - Cleavable glycosides emit an aglycone derivative (<id>_aglycone) alongside
      the original glycoside (<id>_glycoside).
    - Molecules with more than ``MAX_UNSPECIFIED_STEREO_CENTERS`` undefined
      stereocentres are rejected into ``n_chiral_fail`` (unless every undefined centre
      belongs to one simple aliphatic ring, e.g. a natural sugar ring).

    ``enumerate_stereo`` is opt-in: when True the additional enumerated stereoisomers
    are appended as ``derivative_type="stereoisomer"`` derivatives.  ``n_ready`` never
    counts derivatives - only the primary entry of each input row.

    Library cleaning knobs (P0a-5, "库清洗 CLI 化"):
    - ``min_heavy`` / ``max_heavy`` bound the heavy-atom size filter (unchanged
      defaults 3 / 120).
    - ``dedup``: ``"inchikey"`` (default) runs canonical InChIKey deduplication
      with source_herbs tracking **regardless of TCM mode**; ``"none"`` skips it.
      (Before P0a-5 dedup only ran in TCM mode, so ``--no-tcm-mode`` let the same
      salt/tautomer forms through twice.)

    Stage 2 watchdog (P0a-5): 3D embedding + PAINS scan runs either serially in
    the parent (``prep_workers <= 1``, historical behaviour) or in up to
    ``prep_workers`` forked slots, each bounded by ``prep_timeout`` seconds per
    molecule.  A molecule that misses its deadline is killed and counted under
    ``n_prep_timeout`` - a loss bucket of its own, never ``n_prep_fail``.

    ``physiological_ph`` is validated **first**, before any file is parsed and
    before ``lib_dir`` is created: an invalid value (non-finite, or outside
    ``[0, 14]``) must not leave a half-built library directory or a partially
    written registry behind.  ``None`` disables the pH model and skips the check.
    """
    # Validate before touching the filesystem.  A NaN/Inf/out-of-range pH used to
    # reach the chemistry, where NaN silently protonated every basic group and
    # ±Inf silently did nothing - both while the run still claimed to be
    # pH-corrected.  Failing here keeps "no side effects on invalid input".
    physiological_ph = validate_physiological_ph(physiological_ph)
    # P0b-6: validated here (fail closed on an unknown mode) and threaded to every
    # ligand PDBQT so ``--macrocycle-mode rigid`` actually changes preparation, not
    # only routing.  The default stays the legacy ``flexible``; the CLI passes an
    # explicit mode.
    macrocycle_mode = normalize_macrocycle_mode(macrocycle_mode)

    try:
        text = content.decode("utf-8", errors="replace")
    except Exception as exc:
        raise PreparationError(f"无法解码库文件: {exc}") from exc

    suffix = Path(filename).suffix.lower()
    if suffix == ".sdf":
        entries: list[tuple[int, str, str | None]] = list(_iter_sdf(text))
    elif suffix == ".smi":
        entries = list(_iter_smi(text))
    elif suffix == ".csv":
        entries = list(_iter_csv(text))
    else:
        raise PreparationError(f"不支持的库格式：{suffix or '<无扩展名>'}（支持 .sdf/.smi/.csv）。")

    if not entries:
        raise PreparationError("库文件中没有可解析的配体条目。")
    if len(entries) > MAX_LIBRARY_SIZE:
        raise PreparationError(
            f"库条目数 {len(entries)} 超过上限 {MAX_LIBRARY_SIZE}，请先拆分库文件。"
        )

    n_raw = len(entries)
    n_desalt_fail = 0
    n_dedup = 0
    n_chiral_fail = 0
    n_prep_fail = 0
    n_prep_timeout = 0
    n_ready = 0
    dedup_mode = str(dedup or "inchikey").lower()
    if dedup_mode not in ("inchikey", "none"):
        raise PreparationError(f"不支持的 --dedup 取值: {dedup!r}（支持 inchikey|none）")

    library_id = uuid.uuid4().hex[:8]
    lib_dir = registry.ligands_dir / f"lib_{library_id}"
    lib_dir.mkdir(parents=True, exist_ok=True)

    ligand_ids: list[str] = []
    prepared_ligands: list[PreparedLigand] = []
    failed: list[dict[str, Any]] = []
    seen_inchikeys: dict[str, str] = {}
    # P0b-7: canonical aglycone InChIKey -> the single PreparedLigand that owns it.
    seen_aglycone_keys: dict[str, PreparedLigand] = {}
    n_aglycone_merged = 0
    source_herbs: dict[str, list[str]] = {}
    n_stereo_generated = 0
    # Stage-2 work queue (P0a-5): one job per molecule that needs 3D embedding +
    # PAINS scan; results come back by job index so the accounting pass below stays
    # in input order.  ``primary`` jobs count towards n_ready, derivatives do not.
    stage2_jobs: list[tuple[Chem.Mol, str]] = []
    # ``entry_plan[i]`` = what to do with entry i once its Stage-2 results arrive.
    entry_plans: list[dict[str, Any] | None] = [None] * len(entries)

    for entry_pos, (index, payload, entry_name) in enumerate(entries):
        # A. Mol Parsing
        mol: Chem.Mol | None = None
        if suffix == ".sdf":
            mol = Chem.MolFromMolBlock(payload, sanitize=False, removeHs=False)
            if mol is not None:
                try:
                    mol.UpdatePropertyCache(strict=False)
                    Chem.FastFindRings(mol)
                    Chem.SanitizeMol(mol)
                except Exception:
                    mol = None
        else:
            payload_str = payload.strip()
            if any(ch.isspace() for ch in payload_str):
                payload_str = payload_str.split()[0]
            mol = Chem.MolFromSmiles(payload_str)

        if mol is None:
            n_desalt_fail += 1
            failed.append(
                {
                    "index": index,
                    "smiles": payload[:120],
                    "reason": "RDKit 无法解析分子结构",
                }
            )
            log.warning("library entry %d failed: unparseable structure", index)
            continue

        # B. Intelligent Desalting & Whitelist/Size Filter
        clean_mol, desalt_reason = desalt_and_filter(mol, min_heavy=min_heavy, max_heavy=max_heavy)
        if clean_mol is None:
            n_desalt_fail += 1
            failed.append(
                {
                    "index": index,
                    "smiles": payload[:120],
                    "reason": desalt_reason or "脱盐或元素/尺寸过滤失败",
                }
            )
            log.warning("library entry %d failed desalt/filter: %s", index, desalt_reason)
            continue

        # B2. Tautomer / charge standardisation BEFORE InChIKey dedup (P0-4),
        # now with the physiological-pH model (P0b-7).  Order matters: desalting
        # (B) has already stripped counter-ions, so a sodium carboxylate and its
        # free acid reach this point as the same neutral core and still collapse
        # onto one InChIKey after protonation.
        #
        # The change list is computed on the *neutral* tautomer (after charge
        # neutralisation, before protonation), because ``_protonation_plan``
        # matches the neutral groups; running it on the corrected Mol would see
        # ``-COO-``/``-NH+`` and report nothing.
        protonation_changes: list[dict[str, Any]] = []
        neutral_mol = clean_mol
        try:
            neutral_mol = standardize_tautomer_and_charge(clean_mol)
            if physiological_ph is not None:
                protonation_changes = _protonation_plan(neutral_mol, float(physiological_ph))
                clean_mol = standardize_tautomer_and_charge(
                    clean_mol, physiological_ph=physiological_ph
                )
            else:
                clean_mol = neutral_mol
        except Exception as exc:
            log.warning("standardisation failed on entry %d: %s", index, exc)

        # C. Canonical InChIKey (dedup decision below, P0a-5: independent of TCM mode)
        try:
            inchikey = Chem.MolToInchiKey(clean_mol)
        except Exception:
            inchikey = None
        if not inchikey:
            inchikey = Chem.MolToSmiles(clean_mol)

        herb_label = entry_name or f"entry_{index}"
        # ``dedup="inchikey"`` (default) always dedups and keeps the source labels;
        # ``dedup="none"`` skips it entirely.  Before P0a-5 this ran in TCM mode only.
        if dedup_mode == "inchikey":
            if inchikey in seen_inchikeys:
                n_dedup += 1
                source_herbs.setdefault(inchikey, []).append(herb_label)
                log.info("Duplicate InChIKey %s merged (from %s)", inchikey, herb_label)
                continue
            seen_inchikeys[inchikey] = f"entry_{index}"
            source_herbs.setdefault(inchikey, []).append(herb_label)

        # C2. Chiral QC gate: too many undefined stereocentres -> n_chiral_fail
        isomers, chiral_ok = enumerate_stereoisomers_tcm(
            clean_mol,
            max_unspecified_centers=MAX_UNSPECIFIED_STEREO_CENTERS,
            max_isomers=MAX_STEREO_ISOMERS,
        )
        if not chiral_ok and not _unassigned_centers_confined_to_aliphatic_ring(clean_mol):
            n_chiral_fail += 1
            failed.append(
                {
                    "index": index,
                    "smiles": payload[:120],
                    "reason": (
                        f"未定义手性中心超过 {MAX_UNSPECIFIED_STEREO_CENTERS} 个，"
                        "立体化学歧义过大已拦截"
                    ),
                }
            )
            log.warning("library entry %d rejected: too many undefined stereocentres", index)
            continue
        if isomers:
            clean_mol = isomers[0]
        # Extra stereoisomers are opt-in derivatives and never count towards n_ready.
        extra_isomers = isomers[1:] if (enumerate_stereo and chiral_ok) else []

        # D. Base ID & Deglycosylation Check
        base_id = uuid.uuid4().hex[:8]
        is_glycoside = False
        aglycone_mol: Chem.Mol | None = None
        if tcm_mode:
            try:
                aglycone_mol, _ = deglycosylate_tcm_mol(clean_mol)
                if aglycone_mol is not None:
                    is_glycoside = True
            except Exception as exc:
                log.warning("deglycosylation error on entry %d: %s", index, exc)

        primary_id = f"{base_id}_glycoside" if (tcm_mode and is_glycoside) else base_id
        primary_name = entry_name or primary_id

        # E/F/G are *scheduled* here and executed after the parsing loop, so that
        # Stage 2 (embedding) can run under the watchdog in parallel.  Job order is
        # preserved: primary first, then aglycone, then stereoisomers - exactly the
        # order the serial code used to write them.
        plan: dict[str, Any] = {
            "index": index,
            "payload": payload,
            "base_id": base_id,
            "primary_id": primary_id,
            "primary_name": primary_name,
            "is_glycoside": is_glycoside,
            "primary_job": None,
            "aglycone_job": None,
            "stereo_jobs": [],
            # P0b-7: pH provenance, copied onto every derivative's qc_profile so a
            # delivered ligand can always be traced back to its neutral form.
            "protonation_changes": protonation_changes,
            "net_charge": sum(a.GetFormalCharge() for a in clean_mol.GetAtoms()),
            "physiological_ph": physiological_ph,
        }
        plan["primary_job"] = len(stage2_jobs)
        stage2_jobs.append((clean_mol, f"entry {index} primary {primary_id}"))

        # F. Dual-Track Derived Aglycone Preparation (TCM mode only)
        if tcm_mode and is_glycoside and aglycone_mol is not None:
            aglycone_id = f"{base_id}_aglycone"
            aglycone_name = f"{primary_name}_aglycone" if entry_name else aglycone_id
            plan["aglycone_job"] = len(stage2_jobs)
            plan["aglycone_id"] = aglycone_id
            plan["aglycone_name"] = aglycone_name
            # Canonical key for the cross-parent merge (P0b-7).  Computed on the
            # same pH-corrected form the primary went through, so two glycosides
            # that hydrolyse to one aglycone produce one identical key.
            try:
                plan["aglycone_inchikey"] = Chem.MolToInchiKey(aglycone_mol)
            except Exception:
                plan["aglycone_inchikey"] = Chem.MolToSmiles(aglycone_mol)
            stage2_jobs.append((aglycone_mol, f"entry {index} aglycone {aglycone_id}"))

        # G. Optional extra stereoisomer derivatives (opt-in, never counted in n_ready)
        for stereo_idx, stereo_mol in enumerate(extra_isomers, start=1):
            stereo_id = f"{base_id}_stereo{stereo_idx}"
            stereo_name = f"{primary_name}_stereo{stereo_idx}"
            plan["stereo_jobs"].append((len(stage2_jobs), stereo_mol, stereo_id, stereo_name))
            stage2_jobs.append((stereo_mol, f"entry {index} stereoisomer {stereo_id}"))
        entry_plans[entry_pos] = plan

    # ------------------------------------------------------------------
    # Stage 2: 3D embedding + PAINS scan (serial, or fork+pipe watchdog)
    # ------------------------------------------------------------------
    stage2_results = run_stage2_batch(stage2_jobs, prep_workers, prep_timeout)

    # ------------------------------------------------------------------
    # Accounting: write ligands in input order; only here do counters move.
    # ------------------------------------------------------------------
    n_derivative_timeout = 0
    for plan in entry_plans:
        if plan is None:
            continue
        index = plan["index"]
        payload = plan["payload"]
        primary_id = plan["primary_id"]
        primary_name = plan["primary_name"]
        base_id = plan["base_id"]

        # E. Primary Ligand Preparation
        kind, value = stage2_results[plan["primary_job"]]
        if kind == "timeout":
            n_prep_timeout += 1
            failed.append(
                {
                    "index": index,
                    "smiles": payload[:120],
                    "reason": (
                        f"3D 构象生成超过 prep_timeout={prep_timeout:.1f}s 被 watchdog 终止 "
                        "(prep_timeout, 与 prep_failed 分开计数)"
                    ),
                    "bucket": "prep_timeout",
                }
            )
            log.warning("library entry %d timed out in Stage 2 (prep_timeout)", index)
            continue
        if kind == "error":
            n_prep_fail += 1
            failed.append(
                {
                    "index": index,
                    "smiles": payload[:120],
                    "reason": f"3D嵌入或PDBQT生成失败: {value}",
                }
            )
            log.warning("library entry %d prep failed: %s", index, value)
            continue
        mol_3d, min_energy, qc_profile = value
        try:
            qc_profile.derivative_type = "original"
            qc_profile.is_glycoside = plan["is_glycoside"]
            _stamp_ph_provenance(qc_profile, plan)

            ligand = _write_ligand(
                mol_3d,
                source="file" if suffix == ".sdf" else "smiles",
                name=primary_name,
                out_dir=registry.ligands_dir,
                qc_profile=qc_profile,
                min_energy_kcal=min_energy,
                derivative_type="original",
                ligand_id=primary_id,
                macrocycle_mode=macrocycle_mode,
            )
            ligand_ids.append(ligand.id)
            prepared_ligands.append(ligand)
            registry.add_ligand(ligand)
            n_ready += 1
        except Exception as exc:
            n_prep_fail += 1
            failed.append(
                {
                    "index": index,
                    "smiles": payload[:120],
                    "reason": f"3D嵌入或PDBQT生成失败: {exc}",
                }
            )
            log.warning("library entry %d prep failed: %s", index, exc)
            continue

        # F. Dual-Track Derived Aglycone Preparation
        if plan["aglycone_job"] is not None:
            agl_id = plan["aglycone_id"]
            kind, value = stage2_results[plan["aglycone_job"]]
            if kind == "timeout":
                n_derivative_timeout += 1
                log.warning(
                    "Derived aglycone %s timed out in Stage 2 (prep_timeout=%.1fs); "
                    "entry %d keeps only its primary glycoside",
                    agl_id,
                    prep_timeout,
                    index,
                )
            elif kind == "error":
                log.warning("Failed to prepare derived aglycone for entry %d: %s", index, value)
            else:
                agl_3d, agl_min_energy, agl_qc = value
                # P0b-7 cross-parent dedup: two different glycosides (e.g. daidzin
                # and genistin, or the several estradiol glucosides in the MKK4
                # library) can hydrolyse to the SAME aglycone.  Without this the
                # shared aglycone was written once per parent and occupied several
                # Top-100 slots with the same molecule.  One aglycone per canonical
                # InChIKey is kept and every parent is recorded in ``parent_ids``,
                # so the plan's "保留全部 parent_ids 溯源" survives the merge.
                agl_key = plan.get("aglycone_inchikey") or ""
                existing = seen_aglycone_keys.get(agl_key) if agl_key else None
                if existing is not None:
                    n_aglycone_merged += 1
                    # ``parent_ids`` carries parent *IDs* (``<base_id>_glycoside``),
                    # matching ``parent_id`` and the delivery table's ``Parent_ID``
                    # column, so the two can be joined.  The human-readable name
                    # goes to ``parent_names`` instead of polluting the ID list.
                    if primary_id not in existing.parent_ids:
                        existing.parent_ids.append(primary_id)
                    parent_label = primary_name or primary_id
                    if parent_label not in existing.parent_names:
                        existing.parent_names.append(parent_label)
                    log.info(
                        "Shared aglycone from entry %d (%s) already prepared as %s; merged "
                        "(parent_ids=%s)",
                        index,
                        primary_id,
                        existing.id,
                        existing.parent_ids,
                    )
                else:
                    try:
                        agl_qc.derivative_type = "aglycone"
                        agl_qc.parent_glycoside_id = primary_id
                        _stamp_ph_provenance(agl_qc, plan)

                        agl_ligand = _write_ligand(
                            agl_3d,
                            source="smiles",
                            name=plan["aglycone_name"],
                            out_dir=registry.ligands_dir,
                            qc_profile=agl_qc,
                            min_energy_kcal=agl_min_energy,
                            derivative_type="aglycone",
                            parent_id=primary_id,
                            ligand_id=agl_id,
                            macrocycle_mode=macrocycle_mode,
                        )
                        agl_ligand.parent_ids = [primary_id]
                        agl_ligand.parent_names = [primary_name or primary_id]
                        ligand_ids.append(agl_ligand.id)
                        prepared_ligands.append(agl_ligand)
                        registry.add_ligand(agl_ligand)
                        if agl_key:
                            seen_aglycone_keys[agl_key] = agl_ligand
                    except Exception as exc:
                        log.warning(
                            "Failed to prepare derived aglycone for entry %d: %s", index, exc
                        )

        # G. Optional extra stereoisomer derivatives (opt-in, never counted in n_ready)
        for stereo_job, _stereo_mol, stereo_id, stereo_name in plan["stereo_jobs"]:
            kind, value = stage2_results[stereo_job]
            if kind == "timeout":
                n_derivative_timeout += 1
                log.warning(
                    "Stereoisomer %s timed out in Stage 2 (prep_timeout=%.1fs); skipped",
                    stereo_id,
                    prep_timeout,
                )
                continue
            if kind == "error":
                log.warning("Failed to prepare stereoisomer derivative %s: %s", stereo_id, value)
                continue
            stereo_3d, stereo_energy, stereo_qc = value
            try:
                stereo_qc.derivative_type = "stereoisomer"
                stereo_qc.parent_glycoside_id = primary_id
                _stamp_ph_provenance(stereo_qc, plan)

                stereo_ligand = _write_ligand(
                    stereo_3d,
                    source="smiles",
                    name=stereo_name,
                    out_dir=registry.ligands_dir,
                    qc_profile=stereo_qc,
                    min_energy_kcal=stereo_energy,
                    derivative_type="stereoisomer",
                    parent_id=primary_id,
                    ligand_id=stereo_id,
                    macrocycle_mode=macrocycle_mode,
                )
                ligand_ids.append(stereo_ligand.id)
                prepared_ligands.append(stereo_ligand)
                registry.add_ligand(stereo_ligand)
                n_stereo_generated += 1
            except Exception as exc:
                log.warning(
                    "Failed to prepare stereoisomer derivative for entry %d: %s", index, exc
                )

    # Mass-conservation invariant.  Deliberately NOT an ``assert``: ``python -O``
    # strips assertions, and this is the one identity the whole funnel contract
    # rests on, so it must hold in production too.
    total_losses = n_desalt_fail + n_dedup + n_chiral_fail + n_prep_fail + n_prep_timeout
    if n_raw - total_losses != n_ready:
        raise PreparationError(
            f"配体库质量不守恒: raw={n_raw} - losses={total_losses} != ready={n_ready} "
            f"(desalt={n_desalt_fail}, dedup={n_dedup}, chiral={n_chiral_fail}, "
            f"prep_fail={n_prep_fail}, prep_timeout={n_prep_timeout})"
        )

    # Extra dual-track derivatives (aglycones + optional stereoisomers) that entered the
    # docking pool on top of the n_ready primaries.  The screening funnel closes with
    # `n_ready + n_aglycone_generated - losses == docked_success`.
    n_aglycone_generated = len(ligand_ids) - n_ready

    # P0b-7 cross-parent provenance must reach the *persisted* registry, not just
    # memory.  ``registry.add_ligand`` saves on every call, so a merged aglycone -
    # created once, then only mutated in place as further parents are found -
    # was never written back: ``prepare_registry.json`` kept just the first parent
    # while ``library_manifest.json`` (serialized below, at the end) had them all.
    # A process restart therefore silently lost provenance.  One save here, after
    # every ligand and every merge, fixes that without rewriting the whole table
    # once per merge.  It sits *after* the invariant check on purpose: a library
    # that fails the mass balance must not be persisted.
    registry.save()

    manifest = {
        "raw": n_raw,
        "desalt": n_desalt_fail,
        "dedup": n_dedup,
        "chiral_failed": n_chiral_fail,
        "prep_failed": n_prep_fail,
        "prep_timeout": n_prep_timeout,
        "n_derivative_timeout": n_derivative_timeout,
        "prep_workers": max(1, int(prep_workers or 1)),
        "prep_timeout_seconds": float(prep_timeout),
        # ``dedup`` above is the *count* (funnel contract); the policy needs its
        # own key - writing both under one name silently kept only the mode.
        "dedup_mode": dedup_mode,
        "stage2_watchdog": stage2_watchdog_available(prep_workers),
        "min_heavy": min_heavy,
        "max_heavy": max_heavy,
        "physiological_ph": physiological_ph,
        "macrocycle_mode": macrocycle_mode,
        "n_aglycone_merged": n_aglycone_merged,
        "dock_failed": 0,
        "docked_success": n_ready,
        "ready": n_ready,
        "n_ligands": len(ligand_ids),
        "n_aglycone_generated": n_aglycone_generated,
        "n_stereoisomer_generated": n_stereo_generated,
        "total_losses": total_losses,
    }

    lib = PreparedLibrary(
        id=library_id,
        name=name or Path(filename).stem,
        path=str(lib_dir),
        ligand_ids=ligand_ids,
        failed=failed,
        n_raw=n_raw,
        n_desalt_fail=n_desalt_fail,
        n_dedup=n_dedup,
        n_chiral_fail=n_chiral_fail,
        n_prep_fail=n_prep_fail,
        n_prep_timeout=n_prep_timeout,
        n_ready=n_ready,
        source_herbs=source_herbs,
        manifest=manifest,
    )

    # Persist library.json, funnel.csv and the ligand manifest (Task Fix 5 §1)
    (lib_dir / "library.json").write_text(lib.model_dump_json(indent=2), encoding="utf-8")
    # ``prep_timeout`` is its own funnel row (P0a-5): /verify T5 sums the
    # preparation loss buckets, so a package with watchdog kills only closes when
    # the verifier knows this row (cli/commands/verify.py - follow-up).
    funnel_csv = (
        f"raw,{n_raw}\n"
        f"desalt,{n_desalt_fail}\n"
        f"dedup,{n_dedup}\n"
        f"chiral_failed,{n_chiral_fail}\n"
        f"prep_failed,{n_prep_fail}\n"
        f"prep_timeout,{n_prep_timeout}\n"
        f"dock_failed,0\n"
        f"docked_success,{n_ready}\n"
    )
    (lib_dir / "funnel.csv").write_text(funnel_csv, encoding="utf-8")

    # library_manifest.json - top-level dict contract shared with screen_runner:
    #   {"ligands": [<PreparedLigand JSON>, ...], "n_raw": .., "n_ready": ..,
    #    "n_aglycone_generated": ..}
    # so ScreeningRunner can restore smiles / qc_profile / min_energy_kcal even when it
    # only receives the PreparedLibrary object.
    library_manifest = {
        "library_id": library_id,
        "name": lib.name,
        "n_raw": n_raw,
        "n_ready": n_ready,
        "n_aglycone_generated": n_aglycone_generated,
        "n_stereoisomer_generated": n_stereo_generated,
        "n_desalt_fail": n_desalt_fail,
        "n_dedup": n_dedup,
        "n_chiral_fail": n_chiral_fail,
        "n_prep_fail": n_prep_fail,
        "n_prep_timeout": n_prep_timeout,
        "prep_workers": max(1, int(prep_workers or 1)),
        "prep_timeout_seconds": float(prep_timeout),
        "dedup_mode": dedup_mode,
        "stage2_watchdog": stage2_watchdog_available(prep_workers),
        "physiological_ph": physiological_ph,
        "macrocycle_mode": macrocycle_mode,
        "n_aglycone_merged": n_aglycone_merged,
        "ligand_ids": list(ligand_ids),
        "ligands": [ligand.model_dump() for ligand in prepared_ligands],
    }
    (lib_dir / "library_manifest.json").write_text(
        json.dumps(library_manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    log.info(
        "library %s: raw=%d, ready=%d, desalt_fail=%d, dedup=%d, chiral_fail=%d, prep_fail=%d, "
        "prep_timeout=%d, total_ligands=%d (+%d derivatives) [stage2 workers=%d, timeout=%.1fs, "
        "dedup=%s]",
        library_id,
        n_raw,
        n_ready,
        n_desalt_fail,
        n_dedup,
        n_chiral_fail,
        n_prep_fail,
        n_prep_timeout,
        len(ligand_ids),
        n_aglycone_generated,
        max(1, int(prep_workers or 1)),
        float(prep_timeout),
        dedup_mode,
    )
    return lib
