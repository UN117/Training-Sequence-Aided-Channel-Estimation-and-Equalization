"""Receiver: recover the original file from out/rx.npy.

    python restore.py
    python restore.py --rx out/rx.npy --no --out out/no-eq.wav

input:
    out/rx.npy     received signal
    out/probe.json protocol parameters (probe type/length, modulation, data length)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from transform import bits_to_bytes, qpsk_to_bits, seq_zc


def ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


# ---------------------------------------------------------------- Core steps
def find_frame_start(rx: np.ndarray, probe: np.ndarray):
    """Find the frame start via cross-correlation; also return the correlation result (for plotting)."""
    c = np.correlate(rx, probe, mode="valid")
    tau = int(np.argmax(np.abs(c)))
    return tau, c


def estimate_channel(c: np.ndarray, tau: int, n_taps: int, np_len: int):
    """Channel estimation: divide the first L taps of 'probe * channel' by Np to get h_hat."""
    seg = c[tau: tau + n_taps]
    h_hat = np.zeros(n_taps, dtype=np.complex128)
    h_hat[: seg.size] = seg / np_len
    return h_hat


def solve_wiener(rx_probe: np.ndarray, probe: np.ndarray, m_taps: int,
                 reg: float = 0.0, delay: int = 0):
    """Wiener solution: find equalizer w that minimizes ||Xw - d||^2."""
    np_len = probe.size
    first = max(m_taps, delay)
    idx = range(first, np_len)
    X = np.stack([rx_probe[n: n - m_taps: -1] for n in idx])   # (K, M)
    d = np.array([probe[n - delay] for n in idx])              # (K,)

    if reg > 0:
        A = np.vstack([X, np.sqrt(reg) * np.eye(m_taps, dtype=np.complex128)])
        b = np.concatenate([d, np.zeros(m_taps, dtype=np.complex128)])
    else:
        A, b = X, d

    u, *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.conj(u), float(np.mean(np.abs(X @ u - d) ** 2))


def search_delay(rx_probe: np.ndarray, probe: np.ndarray, h_hat: np.ndarray,
                 m_taps: int, reg: float = 0.0, noise_var: float = 0.0):
    """Iterate over equalizer delays and pick the one with the highest SINR."""
    np_len = probe.size
    max_delay = min(m_taps - 1, np_len - m_taps - 8)
    if max_delay < 0:
        raise ValueError("Probe too short to fit this many taps")

    table = []
    best = None
    for d in range(max_delay + 1):
        w, mse_train = solve_wiener(rx_probe, probe, m_taps, reg, d)

        g = np.convolve(h_hat, np.conj(w))
        power = np.abs(g) ** 2
        k = int(np.argmax(power))                 # actual peak of the composite response
        sig = float(power[k])
        inter = float(power.sum() - sig)
        noise = noise_var * float(np.sum(np.abs(w) ** 2))

        sinr = 10.0 * np.log10(sig / max(inter + noise, 1e-30))
        table.append((d, sinr))
        if best is None or sinr > best[1]:
            best = (k, sinr, w, mse_train)

    k, sinr, w, _ = best
    return k, w, sinr, table


def lms_train(rx_probe: np.ndarray, probe: np.ndarray, m_taps: int,
              mu: float, epochs: int, delay: int = 0):
    """Train the equalizer using the probe as the desired response."""
    np_len = probe.size
    w = np.zeros(m_taps, dtype=np.complex128)
    mse_hist = []
    first = max(m_taps, delay)

    for _ in range(epochs):
        for n in range(first, np_len):
            x = rx_probe[n: n - m_taps: -1]        # most recent M samples, reversed
            if x.size != m_taps:
                continue
            y = np.vdot(w, x)                 
            e = probe[n - delay] - y
            w = w + mu * np.conj(e) * x
        # record whole-segment MSE once
        err = 0.0
        for n in range(first, np_len):
            x = rx_probe[n: n - m_taps: -1]
            if x.size != m_taps:
                continue
            e = probe[n - delay] - np.vdot(w, x)
            err += abs(e) ** 2
        mse_hist.append(err / max(1, np_len - first))

    return w, mse_hist


def equalize(rx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Freeze w and equalize the whole signal."""
    return np.convolve(rx, np.conj(w))


# ---------------------------------------------------------------- Main flow
def main() -> int:
    ensure_utf8_console()

    ap = argparse.ArgumentParser(description="Recover file from rx.npy")
    ap.add_argument("--rx", default="out/rx.npy", help="received signal")
    ap.add_argument("--meta", default="out/probe.json", help="protocol parameters")
    ap.add_argument("--out", default=None,
                    help="recovered file path; default out/recovered<original extension>")
    ap.add_argument("--l", dest="n_taps", type=int, default=8,
                    help="number of taps for channel estimation, default 8 (should be >= true path count)")
    ap.add_argument("--m", dest="m_taps", type=int, default=16,
                    help="equalizer order, default 16")
    ap.add_argument("--solver", default="wiener", choices=["wiener", "lms"],
                    help="equalizer solver, default wiener")
    ap.add_argument("--reg", type=float, default=1e-3,
                    help="diagonal loading for the Wiener solution, default 1e-3, suppresses ill-conditioning")
    ap.add_argument("--eq-delay", type=int, default=None,
                    help="equalizer inherent delay. Default not specified = auto search (recommended); "
                         "must be > 0 under strong multipath, otherwise the causal filter cannot be inverted")
    ap.add_argument("--mu", type=float, default=0.02,
                    help="LMS step size, default 0.02 (too large diverges)")
    ap.add_argument("--epochs", type=int, default=10,
                    help="number of epochs to train LMS on the probe, default 10")
    ap.add_argument("--no", action="store_true", 
                    help="skip channel estimation and equalization, baseline only")
    args = ap.parse_args()

    # Equalizer inherent delay. When not specified:
    #   wiener -> None, auto-selected by search_delay
    #   lms    -> 0 (LMS iterates point by point; search is expensive, start with 0)
    if args.eq_delay is not None:
        eq_delay = args.eq_delay
    elif args.solver == "wiener":
        eq_delay = None
    else:
        eq_delay = 0

    # ---------------- Read input ----------------
    rx_path = Path(args.rx)
    meta_path = Path(args.meta)
    if not rx_path.exists():
        print(f"[error] Cannot find {rx_path}, run channel.py first")
        return 1
    if not meta_path.exists():
        print(f"[error] Cannot find {meta_path}, run transform.py first")
        return 1

    rx = np.load(rx_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    np_len = int(meta.get("np_len", meta.get("n", 127)))
    n_data = int(meta["n_data_symbols"])
    n_bytes = int(meta["n_bytes"])

    probe = seq_zc(np_len, int(meta.get("zc_u", meta.get("u", 1))))

    print(f"Received signal  {rx.size} symbols")
    print(f"Protocol         ZC probe {np_len} symbols, QPSK, data {n_data} symbols")

    # Results of each stage, written to channel_estimate*.json at the end
    est = {
        "Received signal": f"{rx.size} symbols",
        "Protocol": f"ZC probe {np_len} symbols, QPSK, data {n_data} symbols",
    }

    # ---------------- 1. Timing ----------------
    tau, c = find_frame_start(rx, probe)
    peak = float(np.abs(c[tau]))
    second = float(np.max(np.delete(np.abs(c), tau)))
    ratio_db = 20 * np.log10(peak / max(second, 1e-12))
    est["Timing"] = {
        "Frame start tau": tau,
        "Correlation peak": round(peak, 1),
        "Second peak": round(second, 1),
        "Peak/second peak": f"{ratio_db:.1f} dB",
    }    

    w = None

    if args.no:
        # --no: skip both channel estimation and equalization
        print()
        print("Skipped channel estimation and equalization")
    else:
        # ---------------- 2. Channel estimation ----------------
        h_hat = estimate_channel(c, tau, args.n_taps, np_len)
        amp_str = "  ".join(f"{abs(v):.2f}" for v in h_hat)
        pha_str = "  ".join(f"{np.angle(v, deg=True):+.0f}°" for v in h_hat)

        est["Channel estimation (c[tau:tau+L] / Np)"] = {
            "Magnitude": amp_str,
            "Phase": pha_str,
        }

        # ---------------- 3. Train equalizer ----------------
        rx_probe = rx[tau: tau + np_len]
        # Noise variance estimate: residual power after subtracting "probe convolved with estimated channel" from probe segment
        r_hat = np.convolve(probe, h_hat)[:np_len]
        noise_var = float(np.mean(np.abs(rx_probe - r_hat) ** 2))

        if args.solver == "wiener":
            if eq_delay is None:
                eq_delay, w, sinr, table = search_delay(
                    rx_probe, probe, h_hat, args.m_taps, args.reg, noise_var)
                est["Equalizer"] = {
                    "Method": "Wiener (delay auto-search)",
                    "Order": args.m_taps,
                    "Candidate delay:SINR": "  ".join(f"{d}:{v:.1f}" for d, v in table[:12]),
                    "Selected delay": eq_delay,
                    "SINR": f"{sinr:.1f} dB",
                    "Noise variance estimate": f"{noise_var:.2e}",
                }
            else:
                w, mse = solve_wiener(rx_probe, probe, args.m_taps,
                                      args.reg, eq_delay)
                est["Equalizer"] = {
                    "Method": "Wiener (fixed delay)",
                    "Order": args.m_taps,
                    "Delay": eq_delay,
                    "Training MSE": round(float(mse), 4),
                }
            est["Equalizer"]["First 4 taps"] = "  ".join(f"{v:.3f}" for v in w[:4])
        else:
            w, mse_hist = lms_train(rx_probe, probe, args.m_taps, args.mu,
                                    args.epochs, eq_delay)
            est["Equalizer"] = {
                "Method": "LMS",
                "Order": args.m_taps,
                "Delay": eq_delay,
                "Step size mu": args.mu,
                "Epochs": args.epochs,
                "MSE per epoch": [round(float(v), 4) for v in mse_hist],
                "Final MSE": round(float(mse_hist[-1]), 4),
            }

    # ---------------- 4. Extract data segment ----------------
    start = tau + np_len
    end = start + n_data

    rx_data = rx[start:end]
    if rx_data.size != n_data:
        print(f"[warning] Data segment only has {rx_data.size}/{n_data} symbols")

    if w is None:
        sym_eq = rx_data
    else:
        y = equalize(rx, w)
        # The equalizer has an inherent delay of eq_delay: y[n] ≈ s[n - eq_delay]
        # so the k-th data symbol must be taken from y[start + eq_delay + k]
        sym_eq = y[start + eq_delay: start + eq_delay + n_data]

    # ---------------- 5. Decision ----------------
    bits_eq = qpsk_to_bits(sym_eq)

    # ---------------- 6. Write recovered file ----------------
    recovered = bits_to_bytes(bits_eq)[:n_bytes]

    if args.out:
        rec_path = Path(args.out)
    else:
        src_name = str(meta.get("source_name", "recovered.bin"))
        ext = Path(src_name).suffix or ".bin"
        
        # Automatically append a suffix depending on whether equalization was skipped
        if args.no:
            rec_path = Path("out") / f"recovered_no{ext}"
        else:
            rec_path = Path("out") / f"recovered{ext}"
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    rec_path.write_bytes(recovered)

    print()
    print("Output")
    print(f"   Wrote     {rec_path}  ({len(recovered)} bytes)")

    est["Output"] = {
        "Wrote": f"{rec_path}  ({len(recovered)} bytes)",
    }
    est_name = "channel_estimate_no.json" if args.no else "channel_estimate.json"
    est_path = Path("out") / est_name
    est_path.parent.mkdir(parents=True, exist_ok=True)
    est_path.write_text(json.dumps(est, ensure_ascii=False, indent=2),
                        encoding="utf-8-sig")
    print(f"   Estimate  {est_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())