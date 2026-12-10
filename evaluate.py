"""Evaluate: compute metrics + plot, all in one program.

    python evaluate.py --original test_audio.wav --recovered out/recovered.wav
    python evaluate.py --original ... --recovered ... --rx out/rx.npy --meta out/probe.json

Metrics are written to out/evaluate.json (evaluation manifest); the terminal only reports the save path and which windows were opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8-sig", errors="replace")
        except Exception:
            pass


# ---------------------------------------------------------------- Bytes / bits
def bit_errors(ref: bytes, rec: bytes):
    """Return (number of erroneous bits, number of bits compared)."""
    n = min(len(ref), len(rec))
    if n == 0:
        return 0, 0
    a = np.unpackbits(np.frombuffer(ref[:n], dtype=np.uint8))
    b = np.unpackbits(np.frombuffer(rec[:n], dtype=np.uint8))
    return int(np.sum(a != b)), int(a.size)


def byte_differences(ref: bytes, rec: bytes) -> int:
    n = min(len(ref), len(rec))
    a = np.frombuffer(ref[:n], dtype=np.uint8)
    b = np.frombuffer(rec[:n], dtype=np.uint8)
    return int(np.sum(a != b))


def first_difference(ref: bytes, rec: bytes):
    """Index of the first differing byte; None if identical."""
    n = min(len(ref), len(rec))
    for i in range(n):
        if ref[i] != rec[i]:
            return i
    return None if len(ref) == len(rec) else n


# ---------------------------------------------------------------- Audio
def read_wav(path: Path):
    """16-bit PCM WAV -> (mono float array, sample rate); returns (None, None) if not a WAV."""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                return None, None
            nch, fs = w.getnchannels(), w.getframerate()
            raw = w.readframes(w.getnframes())
    except Exception:
        return None, None

    x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    return x.reshape(-1, nch).mean(axis=1), fs


def audio_metrics(x: np.ndarray, y: np.ndarray) -> dict:
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    err = y - x

    p_x = float(np.sum(x ** 2))
    p_e = float(np.sum(err ** 2))
    nmse = p_e / p_x if p_x > 0 else float("inf")

    return {
        "samples": int(n),
        "rho": float(np.corrcoef(x, y)[0, 1]) if n > 1 else float("nan"),
        "nmse": nmse,
        "snr_db": (-10.0 * np.log10(nmse)) if nmse > 0 else float("inf"),
        "max_err": float(np.max(np.abs(err))) if n else 0.0,
        "rms_err": float(np.sqrt(np.mean(err ** 2))) if n else 0.0,
    }


def h_from_truth(t: dict) -> np.ndarray:
    """Reconstruct complex taps from the 'Magnitude / Phase' strings in channel_truth.json."""
    mag = np.array([float(x) for x in str(t.get("Amplitude")).split()])
    ang = np.array([float(x.rstrip("°")) for x in str(t.get("Phase")).split()])
    n = min(mag.size, ang.size)
    return mag[:n] * np.exp(1j * np.deg2rad(ang[:n]))


def compare(ref_path: Path, rec_path: Path) -> dict:
    ref = ref_path.read_bytes()
    rec = rec_path.read_bytes()

    n_err, n_bits = bit_errors(ref, rec)
    m = {
        "ref_bytes": len(ref), "rec_bytes": len(rec),
        "ref_md5": hashlib.md5(ref).hexdigest(),
        "rec_md5": hashlib.md5(rec).hexdigest(),
        "same_length": len(ref) == len(rec),
        "byte_diff": byte_differences(ref, rec),
        "first_diff": first_difference(ref, rec),
        "bit_errors": n_err, "bits": n_bits,
        "ber": (n_err / n_bits) if n_bits else None,
    }
    m["md5_equal"] = m["ref_md5"] == m["rec_md5"]

    fx, fs1 = read_wav(ref_path)
    fy, fs2 = read_wav(rec_path)
    if fx is not None and fy is not None and fs1 == fs2:
        m["fs"] = fs1
        m["audio"] = audio_metrics(fx, fy)

    return m


# ---------------------------------------------------------------- STFT
def stft_db(x: np.ndarray, n_fft: int = 256, hop: int = 128):
    win = np.hanning(n_fft)
    n_frames = max(1, 1 + (len(x) - n_fft) // hop)
    S = np.empty((n_fft // 2 + 1, n_frames))
    for i in range(n_frames):
        seg = x[i * hop: i * hop + n_fft]
        if seg.size < n_fft:
            seg = np.pad(seg, (0, n_fft - seg.size))
        S[:, i] = np.abs(np.fft.rfft(seg * win))
    return 20.0 * np.log10(S + 1e-9)


# ---------------------------------------------------------------- Evaluation manifest
def build_manifest(m: dict, ref_path: Path, rec_path: Path,
                   windows: list) -> dict:
    """Organize the three levels of metrics into an archival manifest."""
    off = m["first_diff"]
    man = {
        "Original": {
            "File": ref_path.name,
            "Bytes": m["ref_bytes"],
            "MD5": m["ref_md5"],
        },
        "Recovered": {
            "File": rec_path.name,
            "Bytes": m["rec_bytes"],
            "MD5": m["rec_md5"],
        },
        "MD5 match": m["md5_equal"],
        "Same length": m["same_length"],
        "Byte level": {
            "Different bytes": m["byte_diff"],
            "Total bytes": min(m["ref_bytes"], m["rec_bytes"]),
            "First difference": "None (identical)" if off is None else f"Byte {off}",
        },
        "Bit level": {
            "Erroneous bits": m["bit_errors"],
            "Total bits": m["bits"],
            "BER": m["ber"],
        },
    }

    if "audio" in m:
        a = m["audio"]
        man["Audio level"] = {
            "Sample rate": m.get("fs"),
            "Samples": a["samples"],
            "Correlation coefficient": round(a["rho"], 6),
            "Normalized MSE": a["nmse"],
            "Reconstruction SNR": ("inf (identical)" if not np.isfinite(a["snr_db"])
                                   else f"{a['snr_db']:.2f} dB"),
            "Max absolute error": a["max_err"],
            "RMS error": a["rms_err"],
        }

    man["Conclusion"] = ("BER = 0, byte-for-byte identical" if m["md5_equal"] else "Has bit errors")
    man["Windows"] = windows
    return man


# ---------------------------------------------------------------- Main flow
def main() -> int:
    ensure_utf8_console()

    ap = argparse.ArgumentParser(description="Evaluate recovery quality: manifest + plots")
    ap.add_argument("--original", required=True, help="original file")
    ap.add_argument("--recovered", required=True, help="recovered file")
    ap.add_argument("--rx", default=None, help="received signal npy (for signal-level plots)")
    ap.add_argument("--meta", default="out/probe.json", help="protocol parameters")
    ap.add_argument("--truth", default="out/channel_truth.json",
                    help="true channel parameters (used only for comparison plots)")
    ap.add_argument("--json", default="out/evaluate.json",
                    help="evaluation manifest path, default out/evaluate.json")
    args = ap.parse_args()

    orig_path, rec_path = Path(args.original), Path(args.recovered)
    for p in (orig_path, rec_path):
        if not p.exists():
            print(f"[error] Cannot find {p}")
            return 1

    m = compare(orig_path, rec_path)
    windows = []

    # No audio -> manifest only
    if "audio" not in m:
        man = build_manifest(m, orig_path, rec_path, windows)
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(man, ensure_ascii=False, indent=2),
                       encoding="utf-8-sig")
        print(f"Evaluation manifest  {out}")
        print("Windows opened       0 (not a 16-bit WAV, skipping plots)")
        return 0

    x, fs = read_wav(orig_path)
    y, _ = read_wav(rec_path)

    # ================= Figure 1: waveform fit =================
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    seg = min(int(0.02 * fs), x.size)
    t = np.arange(seg) / fs * 1000
    ax = axes[0, 0]
    ax.plot(t, x[:seg], lw=1.2, label="Original", color="tab:blue")
    ax.plot(t, y[:seg], lw=1.0, ls="--", label="Recovered", color="tab:red")
    ax.set_title("Local waveform (first 20 ms)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    nmin = min(x.size, y.size)
    idx = np.random.default_rng(0).choice(nmin, size=min(20000, nmin), replace=False)
    ax.plot(x[idx], y[idx], ".", ms=2, alpha=0.3, color="tab:purple")
    ax.plot([-1, 1], [-1, 1], "k--", lw=1, label="y = x")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_title(f"Sample scatter   rho = {m['audio']['rho']:.6f}")
    ax.set_xlabel("Original sample")
    ax.set_ylabel("Recovered sample")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    err = (y - x)[:seg * 10]
    ax.plot(np.arange(err.size) / fs * 1000, err, lw=0.8, color="tab:green")
    ax.set_title("Error (recovered - original), first 200 ms")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Error")
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    frame = max(1, int(0.05 * fs))
    nf = min(x.size, y.size) // frame
    rms = np.array([
        np.sqrt(np.mean((y[i * frame:(i + 1) * frame]
                         - x[i * frame:(i + 1) * frame]) ** 2))
        for i in range(nf)
    ])
    ax.plot(np.arange(nf) * 0.05, rms, lw=1.0, color="tab:orange")
    ax.set_title("Per-frame error (every 50 ms)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RMS error")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)

    fig.suptitle("Original vs Recovered — Waveform Fit", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    windows.append({"Window": "Waveform fit",
                    "Content": "Local waveform / sample scatter / error waveform / per-frame error"})

    # ================= Figure 2: spectrum =================
    S1 = stft_db(x, 256, 128)
    S2 = stft_db(y, 256, 128)
    n_common = min(S1.shape[1], S2.shape[1])
    S1, S2 = S1[:, :n_common], S2[:, :n_common]

    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, S, title, lim in (
        (axes2[0], S1, "Original", (-60, 40)),
        (axes2[1], S2, "Recovered", (-60, 40)),
        (axes2[2], S2 - S1, "Difference (recovered - original)", (-40, 40)),
    ):
        im = ax.imshow(S, origin="lower", aspect="auto", cmap="magma",
                       vmin=lim[0], vmax=lim[1],
                       extent=(0, n_common * 128 / fs, 0, fs / 2000))
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (kHz)")
        fig2.colorbar(im, ax=ax, pad=0.02)

    fig2.suptitle("Spectrum Comparison", fontsize=13)
    fig2.tight_layout(rect=(0, 0, 1, 0.94))
    windows.append({"Window": "Spectrum comparison", "Content": "Original / Recovered / Difference"})

    # ================= Figure 3: signal level =================
    if args.rx and Path(args.rx).exists() and Path(args.meta).exists():
        from restore import (equalize, estimate_channel, find_frame_start,
                             search_delay)
        from transform import seq_zc

        rx = np.load(args.rx)
        meta = json.loads(Path(args.meta).read_text(encoding="utf-8-sig"))
        np_len = int(meta.get("np_len", meta.get("n", 127)))
        probe = seq_zc(np_len, int(meta.get("zc_u", meta.get("u", 1))))

        tau, c = find_frame_start(rx, probe)
        h_hat = estimate_channel(c, tau, 8, np_len)

        rx_probe = rx[tau:tau + np_len]
        r_hat = np.convolve(probe, h_hat)[:np_len]
        noise_var = float(np.mean(np.abs(rx_probe - r_hat) ** 2))
        d, w, _sinr, _ = search_delay(rx_probe, probe, h_hat, 16, 0.0, noise_var)
        y_eq = equalize(rx, w)

        start = tau + np_len
        n_data = int(meta["n_data_symbols"])
        rx_data = rx[start:start + n_data]
        eq_data = y_eq[start + d:start + d + n_data]

        fig3, axes3 = plt.subplots(2, 2, figsize=(13, 8))

        ax = axes3[0, 0]
        lo, hi = max(0, tau - 60), min(c.size, tau + 61)
        ax.plot(np.arange(lo, hi), np.abs(c[lo:hi]), lw=1.0)
        ax.axvline(tau, color="tab:red", ls="--", lw=1, label=f"tau = {tau}")
        ax.set_title("Cross-correlation (near the peak)")
        ax.set_xlabel("Lag m")
        ax.set_ylabel("|c[m]|")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)

        ax = axes3[0, 1]
        ax.bar(np.arange(h_hat.size) - 0.2, np.abs(h_hat), 0.4,
               label="Estimate", color="tab:blue")
        if Path(args.truth).exists():
            t = json.loads(Path(args.truth).read_text(encoding="utf-8"))
            try:
                h_true = h_from_truth(t)
            except (KeyError, ValueError):
                h_true = np.array(t["h_real"]) + 1j * np.array(t["h_imag"])
            k = min(h_true.size, h_hat.size)
            ax.bar(np.arange(k) + 0.2, np.abs(h_true[:k]), 0.4,
                   label="True", color="tab:gray")
        ax.set_title("Channel impulse response")
        ax.set_xlabel("Tap")
        ax.set_ylabel("Magnitude")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)

        for ax, sig, title in (
            (axes3[1, 0], rx_data, "Before equalization"),
            (axes3[1, 1], eq_data, "After equalization"),
        ):
            n_show = min(4000, sig.size)
            ax.plot(sig[:n_show].real, sig[:n_show].imag, ".", ms=1.5, alpha=0.35)
            ax.set_title(title)
            ax.set_xlabel("Real")
            ax.set_ylabel("Imag")
            ax.set_aspect("equal")
            ax.grid(alpha=0.25)

        fig3.suptitle("Signal Level", fontsize=13)
        fig3.tight_layout(rect=(0, 0, 1, 0.96))
        windows.append({"Window": "Signal level",
                        "Content": "Cross-correlation / channel impulse response / before-equalization constellation / after-equalization constellation"})

    # ================= Write manifest + brief summary =================
    man = build_manifest(m, orig_path, rec_path, windows)
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(man, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    print(f"Evaluation manifest  {out}")
    print(f"Windows opened       {len(windows)}")
    for i, w in enumerate(windows, start=1):
        print(f"   {i}  {w['Window']:<8}  {w['Content']}")

    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
