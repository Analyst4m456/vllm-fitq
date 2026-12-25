# SPDX-License-Identifier: Apache-2.0
"""Normative FITQ 2.0 15-code trellis ladder and stream layout helpers.

Derived solely from the public FITQ 2.0 specification (`FORMAT.md`, Morrowmake).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FitqCodeSpec:
    code_id: int
    name: str
    bits: float
    family: str
    V: int
    L: int
    kS_c: int
    f_bits: int
    sc: int
    delta: int
    W: int
    q_max: int
    centre: float
    default_unit_hex: int

    @property
    def kS(self) -> int:
        return self.kS_c + self.V * self.f_bits

    @property
    def n_steps(self) -> int:
        return 256 // self.V

    @property
    def needs_s8_xor(self) -> bool:
        return self.q_max > 127

    @property
    def centre_s8(self) -> float:
        return self.centre - 128.0 if self.needs_s8_xor else self.centre


# Frozen FITQ 2.0 hash constants (FORMAT.md §2).
FITQ_K0: tuple[int, int, int, int] = (
    0xA4B0A0D3,
    0x56A38BFB,
    0x67BC822D,
    0xED744423,
)
FITQ_K1: tuple[int, int, int, int] = (
    0xCA260199,
    0xE0A3BAE7,
    0x30541CA5,
    0x6764AA37,
)

# Legacy FITQ 1.0 trellis codes — illegal in container version 2.
LEGACY_V1_CODES: frozenset[str] = frozenset(
    {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"}
)

# Retired container kinds — illegal in container version 2.
RETIRED_KINDS: frozenset[str] = frozenset(
    {"plain6", "int6row", "packed4row", "nvfp4", "mxfp8"}
)

VALID_KINDS_V2: frozenset[str] = frozenset(
    {"packed", "plain8", "int8row", "packedrow", "exact", "signs"}
)

ALL_15_CODE_NAMES: tuple[str, ...] = (
    "fq0p5",
    "fq0p75",
    "fq1",
    "fq1p25",
    "fq1p5",
    "fq1p75",
    "fq2",
    "fq2p5",
    "fq3",
    "fq3p5",
    "fq4",
    "fq4p5",
    "fq5",
    "fq5p5",
    "fq6",
)

CODE_SPECS: dict[str, FitqCodeSpec] = {
    "fq0p5": FitqCodeSpec(0, "fq0p5", 0.50, "V16_LIN", 16, 32, 8, 0, 1, 0, 4, 3, 1.5, 0x3F40BFF2),
    "fq0p75": FitqCodeSpec(1, "fq0p75", 0.75, "V16_TERN", 16, 32, 12, 0, 1, 0, 6, 2, 1.0, 0x3FA43882),
    "fq1": FitqCodeSpec(2, "fq1", 1.00, "U4_V8", 8, 32, 8, 0, 1, 0, 8, 15, 7.5, 0x3E56958A),
    "fq1p25": FitqCodeSpec(3, "fq1p25", 1.25, "Q2", 8, 32, 10, 0, 1, 0, 10, 30, 15.0, 0x3E18AD25),
    "fq1p5": FitqCodeSpec(4, "fq1p5", 1.50, "Q2", 8, 32, 12, 0, 1, 0, 12, 30, 15.0, 0x3E19EED5),
    "fq1p75": FitqCodeSpec(5, "fq1p75", 1.75, "Q2", 4, 32, 7, 0, 1, 0, 14, 30, 15.0, 0x3E24ED9B),
    "fq2": FitqCodeSpec(6, "fq2", 2.00, "Q3", 4, 32, 8, 0, 1, 0, 16, 45, 22.5, 0x3E004030),
    "fq2p5": FitqCodeSpec(7, "fq2p5", 2.50, "Q3", 4, 32, 10, 0, 1, 0, 20, 45, 22.5, 0x3E05617A),
    "fq3": FitqCodeSpec(8, "fq3", 3.00, "Q2", 4, 32, 8, 1, 1, 8, 24, 38, 19.0, 0x3E18A01C),
    "fq3p5": FitqCodeSpec(9, "fq3p5", 3.50, "Q2", 4, 24, 6, 2, 1, 4, 28, 42, 21.0, 0x3E14F4B8),
    "fq4": FitqCodeSpec(10, "fq4", 4.00, "Q3", 4, 32, 8, 2, 1, 4, 32, 57, 28.5, 0x3DF62ACF),
    "fq4p5": FitqCodeSpec(11, "fq4p5", 4.50, "Q3", 4, 32, 10, 2, 1, 4, 36, 57, 28.5, 0x3DFCE181),
    "fq5": FitqCodeSpec(12, "fq5", 5.00, "Q3", 4, 32, 8, 3, 4, 7, 40, 229, 114.5, 0x3D073D59),
    "fq5p5": FitqCodeSpec(13, "fq5p5", 5.50, "Q3", 4, 24, 6, 4, 3, 4, 44, 195, 97.5, 0x3D1DDC2B),
    "fq6": FitqCodeSpec(14, "fq6", 6.00, "Q4", 4, 32, 8, 4, 3, 4, 48, 240, 120.0, 0x3D116618),
}

CODE_ID_TO_SPEC: tuple[FitqCodeSpec, ...] = tuple(
    CODE_SPECS[name] for name in ALL_15_CODE_NAMES
)


def get_code_spec(code: str) -> FitqCodeSpec:
    if code in LEGACY_V1_CODES:
        raise ValueError(
            f"Legacy FITQ 1.0 code {code!r} is illegal in FITQ 2.0 checkpoints."
        )
    spec = CODE_SPECS.get(code)
    if spec is None:
        raise ValueError(f"Unknown FITQ 2.0 trellis code: {code!r}")
    return spec


def ring_word_counts(n_steps: int, spec: FitqCodeSpec) -> tuple[int, int]:
    """Return ``(W_c, W_f)`` uint32 word counts for a ring of ``n_steps`` steps."""
    wc = (n_steps * spec.kS_c + 31) // 32
    if spec.f_bits == 0:
        return wc, 0
    if spec.f_bits == 1:
        return wc, (n_steps + 7) // 8
    if spec.f_bits == 2:
        return wc, n_steps // 4
    if spec.f_bits == 3:
        return wc, (3 * n_steps + 7) // 8
    if spec.f_bits == 4:
        return wc, n_steps // 2
    raise ValueError(f"Unsupported f_bits={spec.f_bits}")


def packedrow_word_count(d: int, spec: FitqCodeSpec) -> int:
    """Return uint32 words per row for ``packedrow`` width ``d`` (FORMAT.md §3)."""
    if d <= 0 or (d % 32) != 0:
        raise ValueError(f"packedrow width d={d} must be a positive multiple of 32")
    if spec.V == 16 and (d % 64) != 0:
        raise ValueError(
            f"packedrow width d={d} must be a multiple of 64 for V=16 code {spec.name}"
        )
    n_full, rem = divmod(d, 256)
    if rem == 0:
        return n_full * spec.W
    n_steps = rem // spec.V
    if (n_steps % 4) != 0 or n_steps * spec.kS_c < spec.L:
        raise ValueError(
            f"Invalid packedrow tail ring: d={d}, rem={rem}, code={spec.name}"
        )
    wc, wf = ring_word_counts(n_steps, spec)
    return n_full * spec.W + wc + wf
