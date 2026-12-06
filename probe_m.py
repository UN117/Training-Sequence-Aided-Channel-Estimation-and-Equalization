"""Search the best m-sequence configuration for N = 2^m - 1.

Criterion: minimise the peak sidelobe of the *aperiodic* autocorrelation,
which is what frame sync actually uses.

    python probe_m.py (default m=7, top=10)
    python probe_m.py --m 7 --top 10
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


# ---------------------------------------------------------------- LFSR
def lfsr_period(taps, m: int) -> int:
    """Return the period of the LFSR started from state 1,0,...,0.
    For a maximal-length configuration this equals 2^m - 1.
    """
    init = tuple([1] + [0] * (m - 1))
    reg = list(init)
    for step in range(1, 2 ** m):
        fb = 0
        for t in taps:
            fb ^= reg[t - 1]
        reg = [fb] + reg[:-1]
        if tuple(reg) == init:
            return step
    return -1


def run_lfsr(taps, state, steps: int) -> np.ndarray:
    reg = list(state)
    out = np.empty(steps, dtype=np.int8)
    for i in range(steps):
        out[i] = reg[-1]
        fb = 0
        for t in taps:
            fb ^= reg[t - 1]
        reg = [fb] + reg[:-1]
    return out


# ---------------------------------------------------------------- metrics
def aperiodic_pslr(p: np.ndarray) -> float:
    """20*log10( max|R[m]| for m != 0 / |R[0]| ), aperiodic."""
    p = np.asarray(p, dtype=complex)
    n = len(p)
    R = np.correlate(p, p, mode="full")[n - 1:]     # lags 0 .. n-1
    peak = np.abs(R[0])
    return float(20.0 * np.log10(np.max(np.abs(R[1:])) / peak))


# ---------------------------------------------------------------- search
def find_polynomials(m: int):
    """All feedback configurations with maximal period."""
    found = []
    for mask in range(1 << (m - 1)):
        taps = [m] + [i + 1 for i in range(m - 1) if (mask >> i) & 1]
        if lfsr_period(taps, m) == 2 ** m - 1:  # lfsr_period returns 
            found.append(taps)
    return found


def main() -> int:
    ensure_utf8_console()

    ap = argparse.ArgumentParser(description="search the best m-sequence")
    ap.add_argument("--m", type=int, default=7, help="LFSR degree, default 7")
    ap.add_argument("--top", type=int, default=10, help="how many to print")
    args = ap.parse_args()

    m = args.m
    N = 2 ** m - 1

    print(f"m = {m},  N = {N}")
    print()

    polys = find_polynomials(m)
    print(f"maximal-length feedback configurations: {len(polys)}")
    for t in polys:
        print("   taps =", t)
    print()

    # ---------- exhaustive search over polynomial x initial state ----------
    results = []
    for taps in polys:
        for s in range(1, 2 ** m):
            state = tuple((s >> i) & 1 for i in range(m))
            if sum(state) == 0:
                continue
            bits = run_lfsr(taps, state, N)
            p = 1.0 - 2.0 * bits
            results.append({
                "taps": taps,
                "state": list(state),
                "pslr": aperiodic_pslr(p),
                "seq": p,
            })

    results.sort(key=lambda r: r["pslr"])       # most negative = best

    print(f"sequences evaluated: {len(results)}")
    print()
    print(f"{'rank':<6}{'taps':<28}{'initial state':<20}{'PSLR':>10}")
    print("-" * 66)
    for i, r in enumerate(results[: args.top], start=1):
        taps = ",".join(str(t) for t in r["taps"])
        state = "".join(str(b) for b in r["state"])
        print(f"{i:<6}{taps:<28}{state:<20}{r['pslr']:>9.2f} dB")

    best = results[0]
    worst = results[-1]
    vals = np.array([r["pslr"] for r in results])

    print()
    print("=" * 66)
    print("best configuration".center(66))
    print("=" * 66)
    print(f"  taps / initial state : {best['taps']} / {best['state']}")
    print(f"  PSLR                 : {best['pslr']:.2f} dB")
    print(f"  worst in search space: {worst['pslr']:.2f} dB")
    print(f"  mean +- std          : {vals.mean():.2f} +- {vals.std():.2f} dB")
    print()
    print(f"  recurrence: s[n] = "
          + " XOR ".join(f"s[n-{t}]" for t in best["taps"]))
    print(f"  first 8 symbols: {np.round(best['seq'][:8], 0)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
