"""Central OS CSPRNG seed utilities for DockStudio.

All stochastic docking, conformer embedding, strain estimation, and multi-seed
verification steps default to drawing 32-bit positive integers in
``[1, 2**31 - 1]`` from the operating system's cryptographically secure
pseudorandom number generator via Python's :mod:`secrets` module, while still
allowing explicit seed overrides for exact replay.
"""

from __future__ import annotations

import secrets
from collections.abc import Collection

SEED_MIN: int = 1
SEED_MAX: int = 2**31 - 1
CSPRNG_SOURCE: str = "os_csprng:python.secrets"


def _validate_bounds(min_value: int, max_value: int) -> None:
    if isinstance(min_value, bool) or not isinstance(min_value, int):
        raise TypeError(f"min_value must be an integer, got {min_value!r}")
    if isinstance(max_value, bool) or not isinstance(max_value, int):
        raise TypeError(f"max_value must be an integer, got {max_value!r}")
    if min_value > max_value:
        raise ValueError(f"min_value ({min_value}) must be <= max_value ({max_value})")


def generate_seed(min_value: int = SEED_MIN, max_value: int = SEED_MAX) -> int:
    """Return a single integer in ``[min_value, max_value]`` from the OS CSPRNG."""
    _validate_bounds(min_value, max_value)
    span = max_value - min_value + 1
    return secrets.randbelow(span) + min_value


def generate_seeds(
    count: int = 3,
    *,
    min_value: int = SEED_MIN,
    max_value: int = SEED_MAX,
    unique: bool = True,
    exclude: Collection[int] | None = None,
) -> list[int]:
    """Return ``count`` OS CSPRNG integer seeds in ``[min_value, max_value]``."""
    _validate_bounds(min_value, max_value)
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an integer, got {count!r}")
    if count < 1:
        raise ValueError(f"count must be a positive integer, got {count!r}")

    excluded = set(exclude) if exclude else set()
    available = (max_value - min_value + 1) - sum(
        1 for val in excluded if min_value <= val <= max_value
    )
    if unique and count > available:
        raise ValueError(
            f"Cannot draw {count} unique seeds from [{min_value}, {max_value}] "
            f"with {len(excluded)} excluded values (available: {available})"
        )

    seeds: list[int] = []
    seen = set(excluded) if unique else set()
    while len(seeds) < count:
        candidate = generate_seed(min_value=min_value, max_value=max_value)
        if candidate in seen:
            continue
        if unique:
            seen.add(candidate)
        seeds.append(candidate)
    return seeds


def parse_seeds_spec(
    spec: str | None,
    *,
    default_count: int = 3,
    min_value: int = 0,
    max_value: int = SEED_MAX,
) -> list[int]:
    """Parse comma-separated seed spec, or draw OS CSPRNG seeds when blank/auto."""
    if spec is None:
        return generate_seeds(default_count)
    stripped = spec.strip()
    if not stripped or stripped.lower() == "auto":
        return generate_seeds(default_count)

    parsed: list[int] = []
    for token in stripped.split(","):
        part = token.strip()
        if not part:
            continue
        val = int(part)
        if not (min_value <= val <= max_value):
            raise ValueError(f"Seed {val} outside allowed range [{min_value}, {max_value}]")
        parsed.append(val)

    if not parsed:
        return generate_seeds(default_count)
    return parsed


def derive_tier2_seeds(base_seed: int, *, explicit: bool = False) -> list[int]:
    """Derive 3 bounded signed-32-bit Tier-2 seeds from ``base_seed``.

    When ``explicit=False`` (default OS CSPRNG run), draw 2 fresh distinct
    CSPRNG seeds excluding ``base_seed``. When ``explicit=True`` (deterministic
    replay), apply bounded offsets inside ``[SEED_MIN, SEED_MAX]`` so seeds near
    ``SEED_MAX`` never overflow docking engines.
    """
    s0 = int(base_seed)
    if not explicit:
        return [s0, *generate_seeds(2, exclude={s0})]
    s1 = s0 + 1024 if s0 <= SEED_MAX - 1024 else s0 - 1024
    s2 = s0 + 2048 if s0 <= SEED_MAX - 2048 else s0 - 2048
    return [s0, s1, s2]
