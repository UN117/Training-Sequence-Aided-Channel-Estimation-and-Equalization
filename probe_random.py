"""Search the best random +/-1 sequence for N = 127.

    python probe_random.py (default 1000 trials, base seed 0, top 10 results)
    python probe_random.py --trials 5000 --top 10

Criterion: peak sidelobe of the *aperiodic* autocorrelation.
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


def aperiodic_pslr(p: np.ndarray) -> float:
    """20*log10( max|R[m]| for m != 0 / |R[0]| ), aperiodic."""
    p = np.asarray(p, dtype=complex)
    n = len(p)
    R = np.correlate(p, p, mode="full")[n - 1:]     # lags 0 .. n-1
    peak = np.abs(R[0])
    return float(20.0 * np.log10(np.max(np.abs(R[1:])) / peak))


def make_random(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice([-1.0, 1.0], size=n).astype(complex)


def main() -> int:
    ensure_utf8_console()

    ap = argparse.ArgumentParser(description="search the best random sequence")
    ap.add_argument("--n", type=int, default=127, help="length, default 127")
    ap.add_argument("--trials", type=int, default=1000, help="how many seeds")
    ap.add_argument("--base-seed", type=int, default=0,
                    help="seeds are base_seed .. base_seed + trials - 1")
    ap.add_argument("--top", type=int, default=10, help="how many to print")
    args = ap.parse_args()

    N, trials = args.n, args.trials

    print(f"N = {N}   seeds searched: {trials}  "
          f"({args.base_seed} .. {args.base_seed + trials - 1})")
    print()

    # ---------- exhaustive search over the seed ----------
    results = []
    for i in range(trials):
        seed = args.base_seed + i
        p = make_random(N, seed)
        results.append({"seed": seed, "pslr": aperiodic_pslr(p), "seq": p})

    results.sort(key=lambda r: r["pslr"])       # most negative = best

    print(f"{'rank':<6}{'seed':<10}{'PSLR':>10}")
    print("-" * 28)
    for i, r in enumerate(results[: args.top], start=1):
        print(f"{i:<6}{r['seed']:<10}{r['pslr']:>9.2f} dB")

    best = results[0]
    worst = results[-1]
    vals = np.array([r["pslr"] for r in results])

    print()
    print("=" * 60)
    print(f"{'best configuration':^60}")
    print("=" * 60)
    print(f"  seed                 : {best['seed']}")
    print(f"  PSLR                 : {best['pslr']:.2f} dB")
    print(f"  worst in search space: {worst['pslr']:.2f} dB  (seed {worst['seed']})")
    print(f"  mean +- std          : {vals.mean():.2f} +- {vals.std():.2f} dB")
    print()
    print(f"  first 8 symbols: {np.round(best['seq'][:8].real, 0)}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
