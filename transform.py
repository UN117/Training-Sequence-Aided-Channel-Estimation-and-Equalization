"""Source file -> complex symbol array (.npy), with a Zadoff-Chu probe prepended.

    python transform.py --file data/test_8k_3s.wav

Output:
    out/tx.npy      complex128 array, length = np_len + number of data symbols
"""

from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path

import numpy as np

ZC_N = 127
ZC_U = 1

QPSK_SCALE = 1.0 / np.sqrt(2.0)


def ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


# ---------------------------------------------------------------- Probe
def seq_zc(n: int = ZC_N, u: int = ZC_U) -> np.ndarray:
    """Generate a Zadoff-Chu sequence of length n with root index u (unit magnitude)."""
    k = np.arange(n, dtype=np.float64)
    phase = -np.pi * u * k * (k + 1) / n
    return np.exp(1j * phase).astype(np.complex128)


# ---------------------------------------------------------------- Modulation / demodulation
# These two are strictly inverse operations.
def bytes_to_bits(raw: bytes) -> np.ndarray:
    """bytes -> 0/1 array (8 bits per byte, most significant bit first)."""
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))


def bits_to_qpsk(bits: np.ndarray) -> np.ndarray:
    """0/1 array -> complex symbols, 2 bits per symbol.

    Convention: b0 determines the real part, b1 determines the imaginary part;
    0 -> -1, 1 -> +1.
    """
    if bits.size % 2 != 0:
        raise ValueError("Number of bits must be even (8 bits per byte, always satisfied)")
    i = 2 * bits[0::2].astype(np.float64) - 1.0
    q = 2 * bits[1::2].astype(np.float64) - 1.0
    return ((i + 1j * q) * QPSK_SCALE).astype(np.complex128)


def qpsk_to_bits(sym: np.ndarray) -> np.ndarray:
    """Complex symbols -> 0/1 array. Deciding means checking which quadrant each falls in."""
    s = np.asarray(sym, dtype=np.complex128) / QPSK_SCALE
    bits = np.empty(2 * s.size, dtype=np.uint8)
    bits[0::2] = (s.real > 0).astype(np.uint8)
    bits[1::2] = (s.imag > 0).astype(np.uint8)
    return bits


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits).tobytes()


# ---------------------------------------------------------------- Main flow
def main() -> int:
    global ZC_N, ZC_U

    ensure_utf8_console()

    ap = argparse.ArgumentParser(description="Source file -> symbol sequence with probe")
    ap.add_argument("--file", required=True, help="Source file (wav / png / txt all fine)")
    ap.add_argument("--np", dest="np_len", type=int, default=ZC_N,
                    help=f"Probe length, default {ZC_N}")
    ap.add_argument("--out", default="out/tx.npy", help="Output npy path")
    args = ap.parse_args()

    src = Path(args.file)
    if not src.exists():
        print(f"[error] Source file not found: {src}")
        return 1

    # 1) Read file -> bytes -> bits
    raw = src.read_bytes()
    bits = bytes_to_bits(raw)

    # 2) Bits -> QPSK symbols
    sym = bits_to_qpsk(bits)

    # 3) Generate probe from the config exported by probe_compare.py
    cfg_path = Path("out/probe_for_transform.json")
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        source = "file"
    else:
        cfg = {}
        source = "DEFAULTS (config not found)"
    cfg_n = int(cfg.get("n", ZC_N))
    cfg_u = int(cfg.get("u", ZC_U))

    print(f"Probe config  {cfg_path} -> kind={cfg.get('kind', 'zc')}, "
          f"n={cfg_n}, u={cfg_u}   [{source}]")
    probe = seq_zc(cfg_n, cfg_u)

    # 4) Assemble frame
    frame = np.concatenate([probe, sym])
    assert frame.size == probe.size + sym.size

    # 5) Save to disk
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, frame)

    # 6) Report
    overhead = probe.size / frame.size * 100
    print(f"Source file  {src.name}  ({len(raw)} bytes)")
    print(f"  Bits         {bits.size}")
    print(f"  Data symbols {sym.size}")
    print(f"Probe         ZC, length {probe.size} symbols (N={cfg_n}, u={cfg_u})")
    print(f"Frame length  {frame.size} symbols  (probe overhead {overhead:.3f}%)")
    print()
    print(f"Wrote  {out}   dtype={frame.dtype}, shape={frame.shape}")
    cfg.update({
        "kind": cfg.get("kind", "zc"),
        "n": cfg_n, "u": cfg_u, "version": 1,
        "source_name": src.name,
        "n_bytes": len(raw),
        "modulation": "qpsk",
        "n_data_symbols": int(sym.size),
        "n_total_symbols": int(frame.size),
    })
    meta_path = Path("out/probe.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                         encoding="utf-8-sig")
    print(f"Wrote  {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())