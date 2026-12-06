"""Rebuild the WAV container header of a corrupted recovered file.

    python fix_wav_header.py --in out/recovered_no-eq.wav
    python fix_wav_header.py --in bad.wav --out good.wav --rate 48000 --channels 2

The default parameters match data/test_48k_15s.wav.
"""

from __future__ import annotations

import argparse
import struct
import sys
import wave
from pathlib import Path


def ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def make_header(data_bytes: int, rate: int, channels: int, bits: int = 16) -> bytes:
    """Canonical 44-byte PCM WAV header."""
    block_align = channels * bits // 8
    byte_rate = rate * block_align
    return (
        b"RIFF"
        + struct.pack("<I", 36 + data_bytes)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<IHHIIHH", 16, 1, channels, rate,
                      byte_rate, block_align, bits)
        + b"data"
        + struct.pack("<I", data_bytes)
    )


def main() -> int:
    ensure_utf8_console()

    ap = argparse.ArgumentParser(description="rebuild the WAV header")
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", default=None,
                    help="default: <input>_playable.wav")
    ap.add_argument("--rate", type=int, default=48000)
    ap.add_argument("--channels", type=int, default=2)
    ap.add_argument("--bits", type=int, default=16)
    ap.add_argument("--data-offset", type=int, default=44,
                    help="where the audio data starts in the corrupted file")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.exists():
        print(f"[error] not found: {src}")
        return 1

    raw = src.read_bytes()
    if len(raw) <= args.data_offset:
        print(f"[error] file too short: {len(raw)} bytes")
        return 1

    data = raw[args.data_offset:]
    header = make_header(len(data), args.rate, args.channels, args.bits)

    dst = Path(args.out) if args.out else src.with_name(src.stem + "_playable.wav")
    dst.write_bytes(header + data)

    # verify by opening the result
    with wave.open(str(dst), "rb") as w:
        nch, sw = w.getnchannels(), w.getsampwidth()
        fs, n = w.getframerate(), w.getnframes()

    print(f"in : {src}  ({len(raw)} bytes)")
    print(f"out: {dst}  ({dst.stat().st_size} bytes)")
    print(f"  header rebuilt: {fs} Hz, {nch} ch, {sw * 8}-bit, "
          f"{n} frames, {n / fs:.2f} s")
    print("  audio samples untouched (still the received, corrupted ones)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
