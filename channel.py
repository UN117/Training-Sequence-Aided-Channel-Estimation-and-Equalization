"""Channel: multipath convolution on the symbol sequence, then AWGN.

    python channel.py (default path=3, delay=37, snr=15)
    python channel.py --snr 10 --paths 3 --delay 37
    python channel.py --snr 20 --paths 5 --seed 7

Input   out/tx.npy
Output  out/rx.npy
        out/channel_truth.json  true channel parameters, for evaluation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


# ---------------------------------------------------------------- Channel
def make_channel(n_paths: int, rng: np.random.Generator) -> np.ndarray:
    """Tapped delay line: first path fixed to 1, later paths weaker and random phase."""
    if n_paths < 1:
        raise ValueError("At least 1 path is required")

    h = np.zeros(n_paths, dtype=np.complex128)
    h[0] = 1.0
    prev_amp = 1.0
    for i in range(1, n_paths):
        amp = prev_amp * rng.uniform(0.3, 0.8)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        h[i] = amp * np.exp(1j * phase)
        prev_amp = amp
    return h


def add_awgn(y: np.ndarray, snr_db: float, rng: np.random.Generator):
    """Add complex Gaussian noise at a given SNR; returns (noisy signal, noise, sigma, measured SNR)."""
    p_sig = float(np.mean(np.abs(y) ** 2))
    sigma = float(np.sqrt(p_sig / 10.0 ** (snr_db / 10.0)))

    noise = (rng.standard_normal(y.size) + 1j * rng.standard_normal(y.size))
    noise = noise * (sigma / np.sqrt(2.0))

    # Compute the measured SNR
    p_noise = float(np.mean(np.abs(noise) ** 2))
    measured = 10.0 * np.log10(p_sig / p_noise)

    return y + noise, noise, sigma, measured


# ---------------------------------------------------------------- Main flow
def main() -> int:
    ensure_utf8_console()

    ap = argparse.ArgumentParser(description="Multipath convolution + Gaussian noise")
    ap.add_argument("--tx", default="out/tx.npy", help="input npy")
    ap.add_argument("--out", default="out/rx.npy", help="output npy")
    ap.add_argument("--truth", default="out/channel_truth.json",
                    help="true channel parameters (evaluation only)")
    ap.add_argument("--snr", type=float, default=15.0, help="SNR in dB, default 15")
    ap.add_argument("--paths", type=int, default=3, help="number of paths, default 3")
    ap.add_argument("--delay", type=int, default=37,
                    help="number of zero symbols inserted before the frame, default 37 (so timing estimation is meaningful)")
    ap.add_argument("--seed", type=int, default=0, help="random seed, default 0")
    ap.add_argument("--no-truth", action="store_true", help="do not write channel_truth.json")
    args = ap.parse_args()

    tx_path = Path(args.tx)
    if not tx_path.exists():
        print(f"[error] Cannot find {tx_path}, run transform.py first")
        return 1

    tx = np.load(tx_path)
    rng = np.random.default_rng(args.seed)

    # 1) Generate the channel
    h = make_channel(args.paths, rng)

    # 2) Convolution (full length, becomes N + L - 1)
    y = np.convolve(tx, h)

    # 3) Add noise
    y_noisy, noise, sigma, measured = add_awgn(y, args.snr, rng)

    # 4) Prepend delay zero symbols so the receiver must locate the start via cross-correlation
    if args.delay > 0:
        pad = np.zeros(args.delay, dtype=np.complex128)
        rx = np.concatenate([pad, y_noisy])
    else:
        rx = y_noisy

    # 5) Save to disk
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, rx)

    # 6) Report
    print(f"Input   {tx_path}   ({tx.size} symbols)")
    print(f"Channel {args.paths} paths, tapped delay line")
    print()
    print(f"Length after convolution  {y.size} symbols (input plus {h.size - 1})")
    print(f"Receive length            {rx.size} symbols")
    print(f"Wrote                     {out}   dtype={rx.dtype}")
    print()
    print(f"Target SNR      {args.snr:.3f} dB")
    print(f"Measured SNR    {measured:.3f} dB")

    # 7) Self-check: is the absolute difference between noise variance and target below 0.1 dB?
    if abs(measured - args.snr) > 0.1:
        print(f"[warning] Measured SNR deviates from target by {abs(measured - args.snr):.2f} dB.")
        return 2

    # 8) Save true parameters
    if not args.no_truth:
        truth = {
            "Note": "For evaluate.py evaluation only.",
            "Paths": args.paths,
            "Delay": args.delay,
            "Snr_db_target": args.snr,
            "Snr_db_measured": measured,
            "Sigma": sigma,
            "Seed": args.seed,
            "Amplitude": "  ".join(f"{abs(v):.2f}" for v in h),
            "Phase": "  ".join(f"{np.angle(v, deg=True):+.0f}°" for v in h),
        }
        truth_path = Path(args.truth)
        truth_path.parent.mkdir(parents=True, exist_ok=True)
        truth_path.write_text(
            json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(f"Channel parameter file {truth_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())