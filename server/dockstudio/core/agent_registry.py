"""Persistent Agent task registry, GPU lease lock, and MCP path sandbox.

Provides:
- ``DOCKSTUDIO_ALLOWED_ROOTS`` path boundary checks with symlink/traversal/null-byte protection.
- SQLite WAL-backed task persistence (survives MCP/HTTP server restarts).
- Atomic per-GPU lease lock with stale-PID auto-reclaim so concurrent agents cannot collide
  on the same GPU device.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import default_data_dir


class PathSandboxError(PermissionError):
    """Raised when an MCP tool path escapes ``DOCKSTUDIO_ALLOWED_ROOTS`` or is malformed."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _pid_is_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def allowed_roots_from_env() -> list[Path]:
    """Parse ``DOCKSTUDIO_ALLOWED_ROOTS`` (split by ``os.pathsep`` and commas)."""
    raw = os.environ.get("DOCKSTUDIO_ALLOWED_ROOTS", "").strip()
    if not raw:
        return []
    roots: list[Path] = []
    for chunk in raw.split(os.pathsep):
        for item in chunk.split(","):
            cleaned = item.strip()
            if not cleaned:
                continue
            roots.append(Path(cleaned).expanduser().resolve(strict=False))
    # Preserve order while deduplicating
    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def validate_mcp_path(
    raw_path: str | Path,
    *,
    allow_nonexistent: bool = True,
    allowed_roots: list[Path] | None = None,
) -> Path:
    """Validate and resolve a path against ``DOCKSTUDIO_ALLOWED_ROOTS`` if configured."""
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise PathSandboxError("路径包含非法空字节 (\\x00)")
    if not raw_str.strip():
        raise PathSandboxError("路径不能为空")

    resolved = Path(raw_str).expanduser().resolve(strict=False)
    roots = allowed_roots if allowed_roots is not None else allowed_roots_from_env()
    if roots and not any(resolved.is_relative_to(root) for root in roots):
        roots_str = ", ".join(str(r) for r in roots)
        raise PathSandboxError(
            f"路径超出 DOCKSTUDIO_ALLOWED_ROOTS 沙盒允许范围: {resolved} (允许: {roots_str})"
        )
    if not allow_nonexistent and not resolved.exists():
        raise FileNotFoundError(f"路径不存在: {resolved}")
    return resolved


SINGLE_PATH_KEYS: frozenset[str] = frozenset(
    {
        "receptor_path",
        "input_path",
        "ligand_path",
        "library_path",
        "out_dir",
        "run_dir",
        "target_path",
        "boltz_dir",
        "path",
        "rmsf_path",
        "timeseries_path",
        "mapping_path",
        "cocrystal_path",
        "cross_val_path",
        "boltz_csv",
        "pose_sdf",
        "ref_sdf",
        "ref_receptor_path",
        "target_receptor_path",
        "work_dir",
        "apply_remediation_from",
    }
)
LIST_PATH_KEYS: frozenset[str] = frozenset({"ligand_paths"})
LABELED_LIST_PATH_KEYS: frozenset[str] = frozenset({"receptors", "runs"})


def validate_tool_arguments(
    tool_name: str,
    args: dict[str, Any],
    *,
    allowed_roots: list[Path] | None = None,
) -> None:
    """Validate every path-bearing argument in an MCP tool call against the path sandbox."""
    _ = tool_name
    roots = allowed_roots if allowed_roots is not None else allowed_roots_from_env()
    for key in SINGLE_PATH_KEYS:
        val = args.get(key)
        if val is not None and str(val).strip() != "":
            validate_mcp_path(str(val), allowed_roots=roots)

    for key in LIST_PATH_KEYS:
        val = args.get(key)
        if isinstance(val, (list, tuple)):
            for item in val:
                if item is not None and str(item).strip() != "":
                    validate_mcp_path(str(item), allowed_roots=roots)

    for key in LABELED_LIST_PATH_KEYS:
        val = args.get(key)
        if isinstance(val, (list, tuple)):
            for item in val:
                if item is None:
                    continue
                s = str(item)
                if "=" in s:
                    _, raw_p = s.split("=", 1)
                    validate_mcp_path(raw_p, allowed_roots=roots)
                elif s.strip():
                    validate_mcp_path(s, allowed_roots=roots)


def default_agent_db_path() -> Path:
    """Return the SQLite path dynamically so tests overriding ``DOCKSTUDIO_DATA_DIR`` stay isolated."""
    env_dir = os.environ.get("DOCKSTUDIO_DATA_DIR", "").strip()
    base = Path(env_dir).expanduser().resolve() if env_dir else default_data_dir()
    return base / "agent_jobs.db"


class AgentRegistry:
    """SQLite WAL-backed task registry and atomic GPU lease coordinator."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._explicit_db_path = Path(db_path).expanduser().resolve() if db_path else None
        self._lock = threading.Lock()
        self._initialized_paths: set[Path] = set()

    @property
    def db_path(self) -> Path:
        return self._explicit_db_path if self._explicit_db_path is not None else default_agent_db_path()

    def _connect(self) -> sqlite3.Connection:
        path = self.db_path
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        if path not in self._initialized_paths:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    command TEXT NOT NULL,
                    argv_json TEXT NOT NULL,
                    pid INTEGER,
                    status TEXT NOT NULL,
                    run_dir TEXT NOT NULL,
                    meta_path TEXT NOT NULL,
                    log_path TEXT NOT NULL,
                    gpu_id TEXT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    exit_code INTEGER,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gpu_leases (
                    gpu_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    owner_pid INTEGER NOT NULL,
                    acquired_at TEXT NOT NULL,
                    heartbeat_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_run_dir ON tasks(run_dir)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_updated_at ON tasks(updated_at)"
            )
            self._initialized_paths.add(path)
        return conn

    @staticmethod
    def _row_to_task_dict(row: sqlite3.Row) -> dict[str, Any]:
        try:
            argv = json.loads(row["argv_json"])
        except (TypeError, json.JSONDecodeError):
            argv = []
        return {
            "task_id": row["task_id"],
            "command": row["command"],
            "argv": argv,
            "pid": row["pid"],
            "status": row["status"],
            "run_dir": row["run_dir"],
            "meta_path": row["meta_path"],
            "log_path": row["log_path"],
            "gpu_id": row["gpu_id"],
            "started_at": row["started_at"],
            "ended_at": row["ended_at"],
            "exit_code": row["exit_code"],
            "updated_at": row["updated_at"],
        }

    def upsert_task(self, meta: dict[str, Any]) -> None:
        now = _utc_now_iso()
        argv = meta.get("argv") or []
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO tasks (
                        task_id, command, argv_json, pid, status, run_dir,
                        meta_path, log_path, gpu_id, started_at, ended_at,
                        exit_code, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(task_id) DO UPDATE SET
                        command=excluded.command,
                        argv_json=excluded.argv_json,
                        pid=excluded.pid,
                        status=excluded.status,
                        run_dir=excluded.run_dir,
                        meta_path=excluded.meta_path,
                        log_path=excluded.log_path,
                        gpu_id=excluded.gpu_id,
                        started_at=excluded.started_at,
                        ended_at=excluded.ended_at,
                        exit_code=excluded.exit_code,
                        updated_at=excluded.updated_at
                    """,
                    (
                        str(meta["task_id"]),
                        str(meta.get("command") or ""),
                        json.dumps(argv, ensure_ascii=False),
                        int(meta["pid"]) if meta.get("pid") is not None else None,
                        str(meta.get("status") or "unknown"),
                        str(meta.get("run_dir") or ""),
                        str(meta.get("meta_path") or ""),
                        str(meta.get("log_path") or ""),
                        str(meta["gpu_id"]) if meta.get("gpu_id") is not None else None,
                        str(meta.get("started_at") or now),
                        str(meta["ended_at"]) if meta.get("ended_at") else None,
                        int(meta["exit_code"]) if meta.get("exit_code") is not None else None,
                        now,
                    ),
                )
            finally:
                conn.close()

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE task_id = ?", (str(task_id),)
                ).fetchone()
                return self._row_to_task_dict(row) if row is not None else None
            finally:
                conn.close()

    def find_by_run_dir(self, run_dir: Path) -> dict[str, Any] | None:
        resolved = str(Path(run_dir).expanduser().resolve(strict=False))
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE run_dir = ? ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                    (resolved,),
                ).fetchone()
                return self._row_to_task_dict(row) if row is not None else None
            finally:
                conn.close()

    def list_tasks(
        self, *, status: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        capped = max(1, min(int(limit), 500))
        with self._lock:
            conn = self._connect()
            try:
                if status:
                    rows = conn.execute(
                        "SELECT * FROM tasks WHERE status = ? ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                        (str(status), capped),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM tasks ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                        (capped,),
                    ).fetchall()
                return [self._row_to_task_dict(r) for r in rows]
            finally:
                conn.close()

    def _reclaim_stale_locked(self, conn: sqlite3.Connection) -> list[str]:
        rows = conn.execute("SELECT gpu_id, task_id, owner_pid FROM gpu_leases").fetchall()
        reclaimed: list[str] = []
        for row in rows:
            owner_pid = int(row["owner_pid"]) if row["owner_pid"] is not None else 0
            if not _pid_is_alive(owner_pid):
                conn.execute("DELETE FROM gpu_leases WHERE gpu_id = ?", (row["gpu_id"],))
                reclaimed.append(str(row["gpu_id"]))
        return reclaimed

    def reclaim_stale_gpu_leases(self) -> list[str]:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                reclaimed = self._reclaim_stale_locked(conn)
                conn.execute("COMMIT")
                return reclaimed
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def acquire_gpu_lease(
        self,
        gpu_id: str,
        task_id: str,
        owner_pid: int,
        candidate_gpus: list[str] | None = None,
    ) -> tuple[bool, str | None, dict[str, Any] | None]:
        """Atomically acquire a lease for ``gpu_id`` (or ``'auto'``).

        Returns ``(acquired, chosen_gpu_id, lease_holder_or_none)``.
        """
        req = str(gpu_id).strip()
        if not req:
            return False, None, {"error": "gpu_id 不能为空"}
        if req.lower() == "auto":
            if candidate_gpus:
                candidates = [str(g).strip() for g in candidate_gpus if str(g).strip()]
            else:
                env_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
                candidates = (
                    [g.strip() for g in env_vis.split(",") if g.strip()] if env_vis else ["0"]
                )
        else:
            candidates = [req]

        now = _utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                for _attempt in range(5):
                    try:
                        conn.execute("BEGIN IMMEDIATE")
                        break
                    except sqlite3.OperationalError:
                        time.sleep(0.05)
                else:
                    return False, None, {"error": "SQLite 锁忙，无法获取 GPU 租约"}

                self._reclaim_stale_locked(conn)
                first_holder: dict[str, Any] | None = None
                for cand in candidates:
                    row = conn.execute(
                        "SELECT * FROM gpu_leases WHERE gpu_id = ?", (cand,)
                    ).fetchone()
                    if row is None or str(row["task_id"]) == str(task_id):
                        conn.execute(
                            """
                            INSERT INTO gpu_leases (gpu_id, task_id, owner_pid, acquired_at, heartbeat_at)
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(gpu_id) DO UPDATE SET
                                task_id=excluded.task_id,
                                owner_pid=excluded.owner_pid,
                                heartbeat_at=excluded.heartbeat_at
                            """,
                            (cand, str(task_id), int(owner_pid), now, now),
                        )
                        conn.execute("COMMIT")
                        return True, cand, None
                    if first_holder is None:
                        first_holder = {
                            "gpu_id": str(row["gpu_id"]),
                            "task_id": str(row["task_id"]),
                            "owner_pid": int(row["owner_pid"]),
                            "acquired_at": str(row["acquired_at"]),
                            "heartbeat_at": str(row["heartbeat_at"]),
                        }
                conn.execute("COMMIT")
                return False, None, first_holder
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def update_gpu_lease_pid(self, gpu_id: str, task_id: str, owner_pid: int) -> None:
        now = _utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    UPDATE gpu_leases
                    SET owner_pid = ?, heartbeat_at = ?
                    WHERE gpu_id = ? AND task_id = ?
                    """,
                    (int(owner_pid), now, str(gpu_id), str(task_id)),
                )
            finally:
                conn.close()

    def release_gpu_lease(self, task_id: str) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "DELETE FROM gpu_leases WHERE task_id = ?", (str(task_id),)
                )
                return int(cur.rowcount or 0)
            finally:
                conn.close()

    def list_gpu_leases(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                self._reclaim_stale_locked(conn)
                rows = conn.execute(
                    "SELECT * FROM gpu_leases ORDER BY gpu_id ASC"
                ).fetchall()
                conn.execute("COMMIT")
                return [
                    {
                        "gpu_id": str(r["gpu_id"]),
                        "task_id": str(r["task_id"]),
                        "owner_pid": int(r["owner_pid"]),
                        "acquired_at": str(r["acquired_at"]),
                        "heartbeat_at": str(r["heartbeat_at"]),
                    }
                    for r in rows
                ]
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
