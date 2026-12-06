"""Search the best Zadoff-Chu root index for N = 127.

Zadoff-Chu:
    p[k] = exp( -j * pi * u * k * (k+1) / N ),   k = 0 .. N-1

The root index u must be coprime with N. Since 127 is prime, every
u in 1..126 qualifies, so the whole space is 126 sequences.

The *periodic* autocorrelation is perfect for every u, but the
*aperiodic* one (which frame sync actually uses) depends strongly on u.
This script measures that dependence and picks the best u.

    python probe_zc.py (defaults to N=127, top=10)
    python probe_zc.py --n 127 --top 10
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def zc(n: int, u: int) -> np.ndarray:
    k = np.arange(n)
    return np.exp(-1j * np.pi * u * k * (k + 1) / n)


def aperiodic_pslr(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=complex)
    n = len(p)
    R = np.correlate(p, p, mode="full")[n - 1:]
    peak = np.abs(R[0])
    return float(20.0 * np.log10(np.max(np.abs(R[1:])) / peak))


def periodic_pslr(p: np.ndarray) -> float:
    """Also report this: it should be ~0 for every u, which is the point."""
    p = np.asarray(p, dtype=complex)
    n = len(p)
    R = np.array([np.sum(np.conj(p) * np.roll(p, -m)) for m in range(1, n)])
    return float(20.0 * np.log10(np.max(np.abs(R)) / n))


def main() -> int:
    ensure_utf8_console()

    ap = argparse.ArgumentParser(description="search the best Zadoff-Chu root")
    ap.add_argument("--n", type=int, default=127, help="length, default 127")
    ap.add_argument("--top", type=int, default=10, help="how many to print")
    args = ap.parse_args()

    N = args.n
    if N % 2 == 0:
        raise SystemExit(f"this form needs an odd N, got {N}")

    us = [u for u in range(1, N) if np.gcd(u, N) == 1]
    print(f"N = {N}   coprime root indices: {len(us)}")
    print()

    results = []
    for u in us:
        p = zc(N, u)
        results.append({
            "u": u,
            "aperiodic": aperiodic_pslr(p),
            "periodic": periodic_pslr(p),
        })

    by_aper = sorted(results, key=lambda r: r["aperiodic"])

    print(f"{'rank':<6}{'u':<8}{'aperiodic PSLR':>18}{'periodic PSLR':>18}")
    print("-" * 52)
    for i, r in enumerate(by_aper[: args.top], start=1):
        print(f"{i:<6}{r['u']:<8}{r['aperiodic']:>16.2f} dB{r['periodic']:>16.1f} dB")

    best = by_aper[0]
    worst = by_aper[-1]
    vals = np.array([r["aperiodic"] for r in results])
    per = np.array([r["periodic"] for r in results])

    print()
    print("=" * 52)
    print("best root index".center(52))
    print("=" * 52)
    print(f"  u                    : {best['u']}")
    print(f"  aperiodic PSLR       : {best['aperiodic']:.2f} dB")
    print(f"  worst u              : {worst['u']}  ({worst['aperiodic']:.2f} dB)")
    print(f"  mean +- std          : {vals.mean():.2f} +- {vals.std():.2f} dB")
    print()
    print(f"  periodic PSLR range  : {per.min():.1f} .. {per.max():.1f} dB")
    print("  (periodic is ~0 for every u; only the aperiodic one depends on u)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
