"""Isolated spawn worker process for Stage-2 3D ligand embedding + PAINS scan.

Launched by :func:`dockstudio.prep.library._run_stage2_spawn_pool` via::

    python -m dockstudio.prep.stage2_worker

Protocol (identical framing to the legacy fork+pipe watchdog):
- Parent sends ``!Q`` big-endian uint64 byte length + pickled ``rdkit.Chem.Mol``.
- Worker computes ``dockstudio.prep.library._stage2_embed(mol)``.
- Worker responds with ``!Q`` byte length + pickled ``("ok", result)`` or
  ``("error", message)`` on the captured real stdout binary buffer.
- On EOF, worker exits cleanly with code ``0``.

Wire hygiene:
- ``proto_out = sys.stdout.buffer`` is captured *before* anything else, and
  ``sys.stdout`` is redirected to ``sys.stderr`` so stray prints from RDKit,
  Meeko, or OpenBabel can never corrupt the binary frame stream.
"""

from __future__ import annotations

import pickle
import struct
import sys
from typing import BinaryIO

_FRAME_HEADER = struct.Struct("!Q")
_MAX_FRAME_BYTES = 512 * 1024 * 1024


def _read_exact(stream: BinaryIO, n_bytes: int) -> bytes | None:
    """Read exactly ``n_bytes`` from ``stream``, returning ``None`` on clean EOF at start."""
    chunks: list[bytes] = []
    remaining = n_bytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            if not chunks:
                return None
            raise EOFError(
                f"Truncated Stage-2 request frame ({n_bytes - remaining}/{n_bytes} bytes)"
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _write_frame(stream: BinaryIO, payload: tuple[str, object]) -> None:
    blob = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(_FRAME_HEADER.pack(len(blob)))
    stream.write(blob)
    stream.flush()


def main() -> int:
    in_stream: BinaryIO = sys.stdin.buffer
    proto_out: BinaryIO = sys.stdout.buffer
    # Redirect text stdout to stderr so C/Python library prints cannot corrupt frames.
    sys.stdout = sys.stderr

    from .library import _stage2_embed

    while True:
        header = _read_exact(in_stream, _FRAME_HEADER.size)
        if header is None:
            return 0
        (length,) = _FRAME_HEADER.unpack(header)
        if length > _MAX_FRAME_BYTES:
            _write_frame(proto_out, ("error", f"Request frame too large: {length} bytes"))
            return 1
        body = _read_exact(in_stream, length)
        if body is None:
            return 0

        try:
            mol = pickle.loads(body)
            result = _stage2_embed(mol)
            payload: tuple[str, object] = ("ok", result)
        except BaseException as exc:
            payload = ("error", f"{type(exc).__name__}: {exc}")

        try:
            _write_frame(proto_out, payload)
        except BrokenPipeError:
            return 0
        except BaseException:
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
