"""Crash-safe compressed streaming archive for intermediate docking poses.

Eliminates tens of thousands of tiny ``tier1/dock_<id>/`` and
``tier2/dock_<id>/seed_<s>/`` scratch directories/files on ExFAT/NFS filesystems
by appending extracted ``MODEL 1`` PDBQT blocks into a single concatenated-gzip
JSONL stream (``intermediate_poses.jsonl.gz``, RFC 1952 §2.2).

Why concatenated gzip members:
- Every record/batch append is an independent, complete gzip member written under
  a thread lock, so even a hard crash / ``SIGKILL`` mid-run never leaves a corrupt
  truncated gzip stream.
- Standard Python ``gzip.open(..., "rt")`` and CLI ``gunzip`` / ``zcat`` read
  concatenated members transparently from start to end, allowing ``dockstudio inspect``
  to query archived poses live while a screening run is still executing.
"""

from __future__ import annotations

import gzip
import json
import shutil
import threading
from pathlib import Path
from typing import Any

SCRATCH_POLICY_COMPACT = "compact"
SCRATCH_POLICY_KEEP = "keep"
SCRATCH_POLICY_PURGE = "purge"
SCRATCH_POLICIES: tuple[str, ...] = (
    SCRATCH_POLICY_COMPACT,
    SCRATCH_POLICY_KEEP,
    SCRATCH_POLICY_PURGE,
)
DEFAULT_SCRATCH_POLICY = SCRATCH_POLICY_COMPACT
ARCHIVE_FILENAME = "intermediate_poses.jsonl.gz"


def resolve_scratch_policy(value: str | None) -> str:
    """Validate and normalize ``--scratch-policy``."""
    mode = str(value or DEFAULT_SCRATCH_POLICY).strip().lower()
    if mode not in SCRATCH_POLICIES:
        raise ValueError(f"scratch_policy must be one of {SCRATCH_POLICIES}, got {value!r}")
    return mode


def extract_model1_pdbqt(pdbqt_path: Path | str | None) -> str | None:
    """Extract the top-ranked ``MODEL 1`` block (or single-pose body) from a PDBQT file."""
    if pdbqt_path is None:
        return None
    path = Path(pdbqt_path)
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not text.strip():
        return None

    lines = text.splitlines()
    has_model = any(ln.startswith("MODEL ") for ln in lines)
    if not has_model:
        if not any(ln.startswith(("ATOM  ", "HETATM", "REMARK VINA RESULT")) for ln in lines):
            return None
        return "\n".join(lines).rstrip() + "\n"

    captured: list[str] = []
    in_first = False
    for ln in lines:
        if ln.startswith("MODEL "):
            if in_first:
                break
            in_first = True
            captured.append(ln)
            continue
        if in_first:
            captured.append(ln)
            if ln.startswith("ENDMDL"):
                break
    if not captured:
        return None
    return "\n".join(captured).rstrip() + "\n"


def safe_rmtree(target: Path | str | None, *, root_guard: Path) -> bool:
    """Remove a scratch subdirectory only if it resolves strictly inside ``root_guard``."""
    if target is None:
        return False
    try:
        p = Path(target).resolve()
        guard = Path(root_guard).resolve()
    except OSError:
        return False
    if p == guard or guard not in p.parents or not p.is_dir():
        return False
    shutil.rmtree(p, ignore_errors=True)
    return not p.exists()


class IntermediatePoseArchive:
    """Thread-safe streaming writer for ``intermediate_poses.jsonl.gz``."""

    def __init__(self, out_dir: Path, *, policy: str = DEFAULT_SCRATCH_POLICY) -> None:
        self.out_dir = Path(out_dir)
        self.policy = resolve_scratch_policy(policy)
        self.path = self.out_dir / ARCHIVE_FILENAME
        self._lock = threading.Lock()
        self._seen_keys: set[tuple[int, str, int | None]] = set()
        self._archived_count = 0
        self._removed_dirs = 0

    @property
    def archived_count(self) -> int:
        return self._archived_count

    @property
    def removed_dirs(self) -> int:
        return self._removed_dirs

    def archive_pose(
        self,
        *,
        tier: int,
        ligand_id: str,
        pose_file: Path | str | None,
        seed: int | None = None,
        affinity: float | None = None,
    ) -> bool:
        """Archive ``MODEL 1`` of ``pose_file`` when policy is ``compact``."""
        if self.policy != SCRATCH_POLICY_COMPACT or pose_file is None:
            return False
        p = Path(pose_file)
        if not p.is_file():
            return False

        key = (int(tier), str(ligand_id), int(seed) if seed is not None else None)
        with self._lock:
            if key in self._seen_keys:
                return True

        model1 = extract_model1_pdbqt(p)
        if not model1:
            return False

        try:
            rel = str(p.resolve().relative_to(self.out_dir.resolve()))
        except (OSError, ValueError):
            rel = p.name

        record = {
            "tier": int(tier),
            "ligand_id": str(ligand_id),
            "seed": int(seed) if seed is not None else None,
            "affinity": round(float(affinity), 4) if affinity is not None else None,
            "source_relpath": rel,
            "model1_pdbqt": model1,
        }
        payload = gzip.compress(
            (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"),
            compresslevel=6,
        )
        with self._lock:
            if key in self._seen_keys:
                return True
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with self.path.open("ab") as fh:
                fh.write(payload)
            self._seen_keys.add(key)
            self._archived_count += 1
        return True

    def archive_and_clean_dir(
        self,
        *,
        tier: int,
        ligand_id: str,
        scratch_dir: Path | str | None,
        pose_file: Path | str | None,
        seed: int | None = None,
        affinity: float | None = None,
    ) -> bool:
        """Archive ``pose_file`` (in ``compact`` mode) and remove ``scratch_dir`` (in ``compact``/``purge``).

        Returns ``True`` iff a valid pose file existed and ``scratch_dir`` was removed.
        """
        if self.policy == SCRATCH_POLICY_KEEP or scratch_dir is None:
            return False
        has_pose = pose_file is not None and Path(pose_file).is_file()
        if not has_pose:
            return False
        if self.policy == SCRATCH_POLICY_COMPACT and not self.archive_pose(
            tier=tier,
            ligand_id=ligand_id,
            pose_file=pose_file,
            seed=seed,
            affinity=affinity,
        ):
            return False
        removed = safe_rmtree(scratch_dir, root_guard=self.out_dir)
        if removed:
            with self._lock:
                self._removed_dirs += 1
        return removed

    def sweep_scratch_roots(
        self, names: tuple[str, ...] = ("tier1", "tier2", "tier3", "docking")
    ) -> dict[str, Any]:
        """Archive any remaining unarchived scratch poses and remove top-level scratch trees."""
        if self.policy == SCRATCH_POLICY_KEEP:
            return {
                "policy": self.policy,
                "archive_path": None,
                "archived_records": self._archived_count,
                "removed_dirs": self._removed_dirs,
            }

        tier_by_root = {"tier1": 1, "tier2": 2, "tier3": 3, "docking": 1}
        for root_name in names:
            root_dir = self.out_dir / root_name
            if not root_dir.is_dir():
                continue
            if self.policy == SCRATCH_POLICY_COMPACT:
                tier_num = tier_by_root.get(root_name, 1)
                for pdbqt in sorted(root_dir.rglob("*.pdbqt")):
                    if not pdbqt.is_file() or pdbqt.name.lower() == "ligand.pdbqt":
                        continue
                    lig_id = self._infer_ligand_id(pdbqt)
                    seed_val = self._infer_seed(pdbqt)
                    if lig_id:
                        self.archive_pose(
                            tier=tier_num,
                            ligand_id=lig_id,
                            pose_file=pdbqt,
                            seed=seed_val,
                            affinity=None,
                        )
            if safe_rmtree(root_dir, root_guard=self.out_dir):
                with self._lock:
                    self._removed_dirs += 1

        return {
            "policy": self.policy,
            "archive_path": self.path.name if self.path.is_file() else None,
            "archived_records": self._archived_count,
            "removed_dirs": self._removed_dirs,
        }

    @staticmethod
    def _infer_ligand_id(pdbqt_path: Path) -> str:
        if pdbqt_path.name.endswith("_out.pdbqt"):
            return pdbqt_path.name[: -len("_out.pdbqt")]
        for part in reversed(pdbqt_path.parts[:-1]):
            if part.startswith("dock_") and len(part) > 5:
                return part[5:]
        return ""

    @staticmethod
    def _infer_seed(pdbqt_path: Path) -> int | None:
        for part in reversed(pdbqt_path.parts[:-1]):
            if part.startswith("seed_"):
                try:
                    return int(part[5:])
                except ValueError:
                    return None
        return None


def read_archived_poses(
    archive_path: Path | str,
    *,
    ligand_id: str | None = None,
    include_pdbqt: bool = False,
) -> list[dict[str, Any]]:
    """Stream archived intermediate poses from ``intermediate_poses.jsonl.gz``."""
    p = Path(archive_path)
    if not p.is_file():
        return []
    target_id = str(ligand_id).strip() if ligand_id is not None else None
    matches: list[dict[str, Any]] = []
    try:
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                if target_id and target_id not in s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                if target_id and str(rec.get("ligand_id") or "") != target_id:
                    continue
                body = str(rec.get("model1_pdbqt") or "")
                item: dict[str, Any] = {
                    "tier": rec.get("tier"),
                    "ligand_id": rec.get("ligand_id"),
                    "seed": rec.get("seed"),
                    "affinity": rec.get("affinity"),
                    "source_relpath": rec.get("source_relpath"),
                    "pdbqt_bytes": len(body.encode("utf-8")),
                }
                if include_pdbqt:
                    item["model1_pdbqt"] = body
                matches.append(item)
    except (OSError, EOFError):
        return matches
    return matches
