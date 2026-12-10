"""Batch WAV speech-rate converter CLI for DrivenData / Mozilla Data Collective evaluation."""
from __future__ import annotations

import argparse
import json
import os
import sys
import wave
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from prosody_src.praf_wsola import convert_speech_rate_praf_wsola


def read_wav_mono(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sw} in {path}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)
    return pcm, sr


def write_wav_mono(path: str, audio: np.ndarray, sr: int) -> None:
    clipped = np.clip(audio, -0.999, 0.999)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert English WAV files with PRAF-WSOLA (default 1.70x MDC duration stretch)")
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--target-stretch", type=float, default=1.70, help="Target duration multiplier (MDC spec: ~1.7x, i.e., rate=0.588235)")
    ap.add_argument("--rate", type=float, default=None, help="Optional explicit playback rate override (1.0 / target_stretch)")
    args = ap.parse_args()
    effective_rate = float(args.rate) if args.rate is not None else (1.0 / float(args.target_stretch))

    os.makedirs(args.output_dir, exist_ok=True)
    manifest = []
    for fn in sorted(os.listdir(args.input_dir)):
        if not fn.lower().endswith(".wav"):
            continue
        in_p = os.path.join(args.input_dir, fn)
        out_p = os.path.join(args.output_dir, fn)
        x, sr = read_wav_mono(in_p)
        y, analysis = convert_speech_rate_praf_wsola(x, sr, target_rate=effective_rate, formant_lock=True)
        write_wav_mono(out_p, y, sr)
        manifest.append({
            "file": fn,
            "sr": sr,
            "in_samples": int(x.size),
            "out_samples": int(y.size),
            "duration_ratio": round(float(y.size) / max(1.0, float(x.size)), 6),
            "target_rate": round(effective_rate, 6),
            "mean_local_stretch": round(float(np.mean(analysis.local_stretch)), 6),
        })
    with open(os.path.join(args.output_dir, "conversion_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"CONVERTED {len(manifest)} WAV FILES AT RATE={effective_rate:.6f} (STRETCH={1.0/effective_rate:.3f}x)")


if __name__ == "__main__":
    main()
