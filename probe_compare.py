"""Compare 7 candidate probe sequences (N = 127) on the *aperiodic* autocorrelation.

During frame sync the receiver only takes a finite-length segment of the
signal and correlates it, so the ends do not wrap around; that is why the
aperiodic autocorrelation is the quantity that matters here.

Run: python probe_compare.py
Output: probe aperiodic db figure, probe aperiodic linear figure, console table
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

N = 127
FLOOR = -60.0

# ---------------------------------------------------------------- best configs
MSEQ_TAPS = (7, 1, 2, 3)
MSEQ_STATE = (1, 1, 1, 1, 1, 1, 1)
MSEQ_SPACE = 2286

ZC_U = 1
ZC_SPACE = 126

RANDOM_SEED = 1739
RANDOM_SPACE = 5000
RANDOM_BEST_DB = -19.80
RANDOM_MEAN_DB = -14.11
RANDOM_STD_DB = 1.51
RANDOM_WORST_DB = -7.59


def ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


# ---------------------------------------------------------------- metrics
def aperiodic_autocorr(p):
    """R[m] = sum_{k=0}^{N-1-m} conj(p[k]) * p[k+m]"""
    p = np.asarray(p, dtype=complex)
    n = len(p)
    R = np.empty(n, dtype=complex)
    for m in range(n):
        R[m] = np.vdot(p[: n - m], p[m:])       # vdot includes conjugation
    return R


def to_db(R):
    mag = np.abs(R) / np.abs(R[0])
    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(mag)
    return np.maximum(db, FLOOR)


# ---------------------------------------------------------------- candidates
def seq_ones(n):
    return np.ones(n, dtype=complex)


def seq_impulse(n):
    p = np.zeros(n, dtype=complex)
    p[0] = 1.0
    return p


def seq_random(n, seed=RANDOM_SEED):
    return np.random.default_rng(seed).choice([-1.0, 1.0], size=n).astype(complex)


def seq_mseq(n, taps, state):
    """m-sequence from feedback taps and initial state.

    s[i] = XOR of the register stages listed in `taps`, then p = 1 - 2*s.
    """
    m = len(state)
    if 2 ** m - 1 != n:
        raise ValueError(f"m-sequence length must be 2^m - 1, {n} is invalid")
    reg = list(state)
    out = np.empty(n)
    for i in range(n):
        out[i] = reg[-1]
        fb = 0
        for t in taps:
            fb ^= reg[t - 1]
        reg = [fb] + reg[:-1]
    return (1 - 2 * out).astype(complex)


def seq_chirp(n):
    k = np.arange(n)
    return np.exp(1j * np.pi * k ** 2 / n).astype(complex)


def seq_legendre(n):
    """Legendre symbol sequence; n must be an odd prime.
    k = 0 is set to -1 so that the amplitude stays constant."""
    residues = {(x * x) % n for x in range(1, n)}
    return np.array([1.0 if k in residues else -1.0 for k in range(n)],
                    dtype=complex)


def seq_zc(n, u=ZC_U):
    k = np.arange(n)
    return np.exp(-1j * np.pi * u * k * (k + 1) / n).astype(complex)


CONFIG_PATH = Path("out/probe_for_transform.json")

def choose_best(rows):
    """Pick the best by PSLR; exclude the impulse (no gain); prefer zc on ties (chirp equals ZC)."""
    usable = [r for r in rows if r["peak"] >= N - 0.5]
    usable.sort(key=lambda r: r["pslr"])
    best = usable[0]
    ties = [r for r in usable if abs(r["pslr"] - best["pslr"]) < 1e-9]
    if len(ties) > 1:
        for r in ties:
            if r["kind"] == "zc":
                return r, len(ties)
    return best, len(ties)


def export_config(winner) -> Path:
    cfg = {"kind": winner["kind"], "n": N,
           "pslr_db": round(float(winner["pslr"]), 4),
           "chosen_from": winner["name"]}
    cfg.update(winner["params"])
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    return CONFIG_PATH

# ---------------------------------------------------------------- main
def main():
    ensure_utf8_console()

    candidates = [
        ("All-ones", 1, seq_ones(N), {"kind": "ones"}),
        ("Impulse", 1, seq_impulse(N), {"kind": "impulse"}),
        (f"Random +/-1 (best of {RANDOM_SPACE})", RANDOM_SPACE,
         seq_random(N, RANDOM_SEED), {"kind": "random", "seed": RANDOM_SEED}),
        ("Legendre", 1, seq_legendre(N), {"kind": "legendre"}),
        (f"m-sequence (best of {MSEQ_SPACE})", MSEQ_SPACE,
         seq_mseq(N, MSEQ_TAPS, MSEQ_STATE),
         {"kind": "mseq", "taps": list(MSEQ_TAPS), "state": list(MSEQ_STATE)}),
        ("Linear chirp", 1, seq_chirp(N), {"kind": "chirp"}),
        (f"Zadoff-Chu (best of {ZC_SPACE})", ZC_SPACE, seq_zc(N, ZC_U),
         {"kind": "zc", "u": ZC_U}),
    ]

    rows = []
    for name, space, p, cfg in candidates:
        R = aperiodic_autocorr(p)
        side = np.abs(R[1:]).max()
        peak = np.abs(R[0])
        with np.errstate(divide="ignore"):
            pslr = 20.0 * np.log10(side / peak)
        rows.append({
            "name": name, "space": space, "R": R, "db": to_db(R),
            "pslr": pslr, "side": side, "peak": peak, "kind": cfg["kind"],
            "params": {k: v for k, v in cfg.items() if k != "kind"},
            "finalist": name.startswith(("m-sequence", "Zadoff")),
        })

    def fmt_pslr(v):
        return "   -inf (none)" if not np.isfinite(v) else f"{v:>9.2f} dB"

    print(f"N = {N}")
    print(f"{'sequence':<34}{'space':>7}{'max side':>10}{'PSLR':>14}")
    print("-" * 66)
    for r in sorted(rows, key=lambda d: d["pslr"]):
        print(f"{r['name']:<34}{r['space']:>7}{r['side']:>10.2f}"
              f"{fmt_pslr(r['pslr'])}")
    print()
    print(f"m-sequence : taps={MSEQ_TAPS}, state={MSEQ_STATE}")
    print(f"Zadoff-Chu : u={ZC_U}")
    print(f"Random     : seed {RANDOM_SEED} (best of {RANDOM_SPACE}); "
          f"range {RANDOM_WORST_DB:.2f} .. {RANDOM_BEST_DB:.2f} dB, "
          f"mean {RANDOM_MEAN_DB:.2f} +- {RANDOM_STD_DB:.2f} dB")
    winner, n_ties = choose_best(rows)
    cfg_file = export_config(winner)
    print(f"Exported   : {cfg_file}")
    print()

    m_axis = np.arange(N)

    # ---------------- Figure 1: dB view ----------------
    fig, axes = plt.subplots(4, 2, figsize=(13, 11), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, r in zip(axes[:7], rows):
        color = "tab:red" if r["finalist"] else "tab:blue"
        ax.vlines(m_axis, FLOOR, r["db"], lw=0.8, color=color)
        ax.plot(0, 0.0, "o", ms=6, color="black", zorder=5)
        if np.isfinite(r["pslr"]) and r["pslr"] > FLOOR + 1:
            ax.axhline(r["pslr"], color="gray", ls="--", lw=0.9)
        txt = "-inf" if not np.isfinite(r["pslr"]) else f"{r['pslr']:.1f} dB"
        suffix = "  (= ZC)" if "chirp" in r["name"] else ""
        ax.set_title(f"{r['name']}{suffix}    sidelobe {txt}", fontsize=10)
        ax.text(0.97, 0.90, f"peak {r['peak']:.0f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7",
                          alpha=0.85))
        ax.grid(alpha=0.25)

    for ax in axes:
        ax.set_ylim(FLOOR - 2, 6)
        ax.set_xlim(-2, N + 1)

    ax = axes[7]
    for r in rows:
        is_chirp = "chirp" in r["name"]
        ax.plot(m_axis, r["db"],
                lw=2.2 if is_chirp else (1.6 if r["finalist"] else 1.0),
                ls="--" if is_chirp else "-",
                alpha=1.0 if r["finalist"] or is_chirp else 0.7,
                label=r["name"])
    ax.set_title("Overlay  (dashed = chirp, coincides with ZC)", fontsize=10)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)
    ax.set_ylim(FLOOR - 2, 6)
    ax.set_xlim(-2, N + 1)
    ax.grid(alpha=0.25)

    for ax in axes:
        ax.set_xlabel("Lag  m")
        ax.set_ylabel("Relative to peak (dB)")

    fig.suptitle(f"Aperiodic autocorrelation (N = {N})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    # ---------------- Figure 2: linear view ----------------
    fig2, axes2 = plt.subplots(4, 2, figsize=(13, 10), sharex=True, sharey=True)
    axes2 = axes2.ravel()

    for ax, r in zip(axes2[:7], rows):
        mag = np.abs(r["R"]) / np.abs(r["R"][0])
        color = "tab:red" if r["finalist"] else "tab:green"
        ax.vlines(m_axis, 0, mag, lw=0.8, color=color)
        ax.plot(0, mag[0], "o", ms=6, color="black", zorder=5)
        ax.set_title(f"{r['name']}    peak {r['peak']:.0f}", fontsize=10)
        ax.grid(alpha=0.25)

    axes2[7].axis("off")

    for ax in axes2:
        ax.set_ylim(0, 1.08)
        ax.set_xlim(-2, N + 1)
    for ax in axes2[:7]:
        ax.set_xlabel("Lag  m")
        ax.set_ylabel("|R[m]| / |R[0]|")

    fig2.suptitle(f"Aperiodic autocorrelation (N = {N}) — linear view",
                  fontsize=13)
    fig2.tight_layout(rect=(0, 0, 1, 0.96))

    plt.show()


if __name__ == "__main__":
    main()