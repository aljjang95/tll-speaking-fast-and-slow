"""Deterministic 8-test verification & ablation suite for PRAF-WSOLA."""
from __future__ import annotations

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from prosody_src.praf_wsola import (
    PhoneticRegime,
    analyze_phonetic_regimes,
    cepstral_spectral_envelope,
    convert_speech_rate_praf_wsola,
    uniform_phase_vocoder_baseline,
)


def synthesize_english_cvcpvc_utterance(sr: int = 16000, f0_hz: float = 135.0) -> tuple[np.ndarray, list[int]]:
    """Synthesize a realistic multi-formant English CVC-Pause-CVC utterance with crisp plosive bursts.

    Structure (total 1.60 s):
      0.00-0.06s: silence
      0.06-0.09s: /p/ unvoiced plosive burst (sharp 4ms transient + aspiration)
      0.09-0.44s: /a/ voiced vowel (F1=730 Hz, F2=1090 Hz, F3=2440 Hz)
      0.44-0.47s: /t/ alveolar stop burst
      0.47-0.75s: inter-phrase prosodic pause (280 ms)
      0.75-0.78s: /k/ velar plosive burst
      0.78-1.28s: /i/ voiced vowel (F1=290 Hz, F2=2290 Hz, F3=3010 Hz) with slight F0 declination
      1.28-1.60s: trailing phrase pause
    """
    n = int(sr * 1.60)
    y = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(20270119)
    burst_onsets = [int(0.062 * sr), int(0.442 * sr), int(0.752 * sr)]

    for onset in burst_onsets:
        burst_len = int(0.018 * sr)
        env = np.exp(-np.linspace(0.0, 5.5, burst_len))
        noise = rng.standard_normal(burst_len)
        # High-frequency plosive release energy
        noise = np.diff(np.concatenate([[0.0], noise]))
        y[onset : onset + burst_len] += 0.55 * noise * env

    def render_vowel(start_s: float, end_s: float, formants: list[tuple[float, float]], f0_start: float, f0_end: float) -> None:
        i0, i1 = int(start_s * sr), int(end_s * sr)
        m = i1 - i0
        t = np.arange(m, dtype=np.float64) / sr
        f0_curve = np.linspace(f0_start, f0_end, m)
        phase = 2.0 * np.pi * np.cumsum(f0_curve) / sr
        # Rosenberg-like glottal pulse train rich in harmonics
        glottal = np.zeros(m, dtype=np.float64)
        for h in range(1, 28):
            glottal += (1.0 / (h ** 1.15)) * np.sin(h * phase)
        # Apply 2-pole resonators for F1, F2, F3 vocal-tract identity
        spec = np.fft.rfft(glottal)
        freqs = np.fft.rfftfreq(m, d=1.0 / sr)
        H = np.zeros_like(freqs)
        for fc, bw in formants:
            H += 1.0 / np.sqrt(1.0 + ((freqs - fc) / (bw * 0.5)) ** 2)
        shaped = np.fft.irfft(spec * H, n=m)
        shaped /= np.max(np.abs(shaped)) + 1e-9
        win = np.ones(m, dtype=np.float64)
        edge = min(int(0.015 * sr), m // 4)
        win[:edge] = np.linspace(0.0, 1.0, edge)
        win[-edge:] = np.linspace(1.0, 0.0, edge)
        y[i0:i1] += 0.48 * shaped * win

    render_vowel(0.09, 0.44, [(730.0, 90.0), (1090.0, 110.0), (2440.0, 160.0)], f0_hz, f0_hz * 0.96)
    render_vowel(0.78, 1.28, [(290.0, 70.0), (2290.0, 130.0), (3010.0, 180.0)], f0_hz * 1.03, f0_hz * 0.90)
    return y, burst_onsets


def estimate_median_f0(audio: np.ndarray, sr: int) -> float:
    analysis = analyze_phonetic_regimes(audio, sr, target_rate=1.0)
    voiced = analysis.regimes == PhoneticRegime.VOICED_NUCLEUS
    if not np.any(voiced):
        return 0.0
    t0 = analysis.pitch_periods[voiced]
    return float(sr / np.median(t0))


def peak_onset_sharpness(audio: np.ndarray, sr: int) -> float:
    """Measure 99.5th-to-median short-time derivative ratio (captures crispness of plosive attacks)."""
    win = int(0.004 * sr)
    diff_sq = np.diff(audio, prepend=audio[0]) ** 2
    kernel = np.ones(win) / win
    env = np.convolve(diff_sq, kernel, mode="same")
    active = env[env > 1e-8]
    if active.size < 10:
        return 0.0
    return float(np.percentile(active, 99.5) / (np.median(active) + 1e-10))


class TestPrafWsola(unittest.TestCase):
    def setUp(self) -> None:
        self.sr = 16000
        self.utterance, self.bursts = synthesize_english_cvcpvc_utterance(sr=self.sr, f0_hz=138.0)

    def test_1_exact_duration_accuracy_across_rates(self) -> None:
        for rate in (0.55, 0.68, 0.75, 0.85):
            y, _ = convert_speech_rate_praf_wsola(self.utterance, self.sr, target_rate=rate)
            expected = int(round(self.utterance.size / rate))
            self.assertEqual(y.size, expected)
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertLessEqual(float(np.max(np.abs(y))), 1.0)

    def test_2_regime_classifier_separates_pauses_transients_and_vowels(self) -> None:
        analysis = analyze_phonetic_regimes(self.utterance, self.sr, target_rate=0.65)
        counts = {r: int(np.sum(analysis.regimes == r)) for r in PhoneticRegime}
        self.assertGreater(counts[PhoneticRegime.PROSODIC_PAUSE], 20)
        self.assertGreater(counts[PhoneticRegime.VOICED_NUCLEUS], 45)
        self.assertGreater(counts[PhoneticRegime.TRANSIENT_CONSONANT], 3)

    def test_3_nonlinear_rate_allocation_protects_transients_and_hits_exact_budget(self) -> None:
        rate = 0.62
        analysis = analyze_phonetic_regimes(self.utterance, self.sr, target_rate=rate)
        mean_stretch = float(np.mean(analysis.local_stretch))
        self.assertAlmostEqual(mean_stretch, 1.0 / rate, places=6)
        t_stretch = float(np.mean(analysis.local_stretch[analysis.regimes == PhoneticRegime.TRANSIENT_CONSONANT]))
        v_stretch = float(np.mean(analysis.local_stretch[analysis.regimes == PhoneticRegime.VOICED_NUCLEUS]))
        p_stretch = float(np.mean(analysis.local_stretch[analysis.regimes == PhoneticRegime.PROSODIC_PAUSE]))
        self.assertLess(t_stretch, v_stretch)
        self.assertGreater(p_stretch, v_stretch)

    def test_4_speaker_f0_preservation_under_heavy_slowdown(self) -> None:
        f0_orig = estimate_median_f0(self.utterance, self.sr)
        y_slow, _ = convert_speech_rate_praf_wsola(self.utterance, self.sr, target_rate=0.65)
        f0_slow = estimate_median_f0(y_slow, self.sr)
        self.assertLess(abs(f0_orig - f0_slow), 3.0)

    def test_5_speaker_formant_envelope_identity_lock(self) -> None:
        env_orig = cepstral_spectral_envelope(self.utterance, self.sr)
        y_locked, _ = convert_speech_rate_praf_wsola(self.utterance, self.sr, target_rate=0.64, formant_lock=True)
        env_locked = cepstral_spectral_envelope(y_locked, self.sr)
        cos_sim = float(np.dot(env_orig, env_locked) / (np.linalg.norm(env_orig) * np.linalg.norm(env_locked)))
        self.assertGreater(cos_sim, 0.992)

    def test_6_plosive_transient_sharpness_beats_uniform_phase_vocoder(self) -> None:
        y_praf, _ = convert_speech_rate_praf_wsola(self.utterance, self.sr, target_rate=0.62)
        y_pvoc = uniform_phase_vocoder_baseline(self.utterance, self.sr, target_rate=0.62)
        sharp_praf = peak_onset_sharpness(y_praf, self.sr)
        sharp_pvoc = peak_onset_sharpness(y_pvoc, self.sr)
        self.assertGreater(sharp_praf, sharp_pvoc * 1.15)

    def test_7_identity_rate_returns_bit_exact_waveform(self) -> None:
        y_id, _ = convert_speech_rate_praf_wsola(self.utterance, self.sr, target_rate=1.0)
        np.testing.assert_allclose(y_id, self.utterance, atol=1e-12)

    def test_8_cleanroom_zero_secret_or_proprietary_leak(self) -> None:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        banned = ["sk-", "ghp_", "xoxb-", "wadiz", "403823", "dpapi", "secret_key"]
        for dirpath, _, filenames in os.walk(root):
            if ".git" in dirpath or "__pycache__" in dirpath:
                continue
            for fn in filenames:
                if fn == os.path.basename(__file__):
                    continue
                if fn.endswith((".py", ".md", ".html", ".json")):
                    with open(os.path.join(dirpath, fn), "r", encoding="utf-8") as fh:
                        txt = fh.read().lower()
                    for b in banned:
                        self.assertNotIn(b, txt, f"Found banned token {b} in {fn}")


if __name__ == "__main__":
    unittest.main()
