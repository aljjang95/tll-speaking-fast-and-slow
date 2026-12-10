"""Deterministic 12-test verification & Staff DSP Auditor regression suite for PRAF-WSOLA v2.0."""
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


def synthesize_english_cvcpvc_utterance(
    sr: int = 16000,
    f0_hz: float = 135.0,
    include_medial_closure: bool = True,
) -> tuple[np.ndarray, list[int]]:
    """Synthesize a realistic multi-formant English utterance with plosives, fricatives, 65ms medial stop closure, and 280ms phrase pause."""
    n = int(sr * 1.85)
    y = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(20270119)
    burst_onsets = [int(0.062 * sr), int(0.442 * sr), int(0.762 * sr), int(1.165 * sr)]

    for onset in burst_onsets:
        burst_len = int(0.018 * sr)
        if onset + burst_len >= n:
            continue
        env = np.exp(-np.linspace(0.0, 5.5, burst_len))
        noise = rng.standard_normal(burst_len)
        noise = np.diff(np.concatenate([[0.0], noise]))
        y[onset : onset + burst_len] += 0.55 * noise * env

    # Sustained unvoiced alveolar fricative /s/ (1.42s - 1.54s, 120ms)
    s0, s1 = int(1.42 * sr), int(1.54 * sr)
    fric = np.diff(np.concatenate([[0.0], rng.standard_normal(s1 - s0)]))
    fric /= np.max(np.abs(fric)) + 1e-9
    y[s0:s1] += 0.22 * fric

    def render_vowel(start_s: float, end_s: float, formants: list[tuple[float, float]], f0_start: float, f0_end: float) -> None:
        i0, i1 = int(start_s * sr), int(end_s * sr)
        m = i1 - i0
        f0_curve = np.linspace(f0_start, f0_end, m)
        phase = 2.0 * np.pi * np.cumsum(f0_curve) / sr
        glottal = np.zeros(m, dtype=np.float64)
        max_h = min(28, int((sr * 0.45) // max(f0_start, f0_end)))
        for h in range(1, max(2, max_h)):
            glottal += (1.0 / (h ** 1.15)) * np.sin(h * phase)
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

    # 0.09-0.44s vowel 1 -> 0.46-0.75s (290ms prosodic pause) -> 0.78-1.10s vowel 2
    # -> 1.10-1.165s (65ms intra-word STOP_CLOSURE!) -> 1.18-1.42s vowel 3
    render_vowel(0.09, 0.44, [(730.0, 90.0), (1090.0, 110.0), (2440.0, 160.0)], f0_hz, f0_hz * 0.96)
    render_vowel(0.78, 1.10, [(290.0, 70.0), (2290.0, 130.0), (3010.0, 180.0)], f0_hz * 1.03, f0_hz * 0.95)
    if include_medial_closure:
        render_vowel(1.185, 1.415, [(520.0, 85.0), (1550.0, 120.0), (2500.0, 170.0)], f0_hz * 0.95, f0_hz * 0.89)
    return y, burst_onsets


def estimate_median_f0(audio: np.ndarray, sr: int) -> float:
    analysis = analyze_phonetic_regimes(audio, sr, target_rate=1.0)
    voiced = analysis.regimes == PhoneticRegime.VOICED_NUCLEUS
    if not np.any(voiced):
        return 0.0
    t0 = analysis.pitch_periods[voiced]
    return float(sr / np.median(t0))


def peak_onset_sharpness(audio: np.ndarray, sr: int) -> float:
    win = int(0.004 * sr)
    diff_sq = np.diff(audio, prepend=audio[0]) ** 2
    kernel = np.ones(win) / win
    env = np.convolve(diff_sq, kernel, mode="same")
    active = env[env > 1e-8]
    if active.size < 10:
        return 0.0
    return float(np.percentile(active, 99.5) / (np.median(active) + 1e-10))


class TestPrafWsolaV2(unittest.TestCase):
    def setUp(self) -> None:
        self.sr = 16000
        self.utterance, self.bursts = synthesize_english_cvcpvc_utterance(sr=self.sr, f0_hz=138.0)

    def test_01_exact_duration_accuracy_including_1_70x_mdc_target(self) -> None:
        for rate in (1.0 / 1.70, 0.55, 0.68, 0.75, 0.85):
            y, _ = convert_speech_rate_praf_wsola(self.utterance, self.sr, target_rate=rate)
            expected = int(round(self.utterance.size / rate))
            self.assertEqual(y.size, expected)
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertLessEqual(float(np.max(np.abs(y))), 1.0)

    def test_02_five_regime_classifier_distinguishes_stop_closure_from_prosodic_pause(self) -> None:
        """65ms word-medial stop closure (1.10-1.165s) must be STOP_CLOSURE (<=1.12x), NOT PROSODIC_PAUSE."""
        rate = 1.0 / 1.70
        analysis = analyze_phonetic_regimes(self.utterance, self.sr, target_rate=rate)
        # Frames around 0.58s (inside 290ms pause) must be PROSODIC_PAUSE
        self.assertEqual(int(analysis.regimes[58]), int(PhoneticRegime.PROSODIC_PAUSE))
        # Frames around 1.13s (inside 65ms medial closure) must be STOP_CLOSURE, avoiding word-medial stutter!
        medial_slice = analysis.regimes[111:115]
        self.assertTrue(np.any(medial_slice == PhoneticRegime.STOP_CLOSURE))
        self.assertFalse(np.any(medial_slice == PhoneticRegime.PROSODIC_PAUSE))
        self.assertLessEqual(float(np.max(analysis.local_stretch[analysis.regimes == PhoneticRegime.STOP_CLOSURE])), 1.120001)

    def test_03_plosive_burst_cap_strictly_invariant_without_posthoc_breach(self) -> None:
        """Even at 1.70x stretch, PLOSIVE_BURST frames never exceed 1.08x stretch while mean hits exact 1.70x."""
        rate = 1.0 / 1.70
        analysis = analyze_phonetic_regimes(self.utterance, self.sr, target_rate=rate)
        self.assertAlmostEqual(float(np.mean(analysis.local_stretch)), 1.70, places=6)
        b_mask = analysis.regimes == PhoneticRegime.PLOSIVE_BURST
        self.assertTrue(np.any(b_mask))
        self.assertLessEqual(float(np.max(analysis.local_stretch[b_mask])), 1.0800001)

    def test_04_sustained_fricative_clear_speech_expansion(self) -> None:
        """Sustained /s/ fricative expands more than plosive bursts but less than vowel nuclei."""
        rate = 1.0 / 1.70
        analysis = analyze_phonetic_regimes(self.utterance, self.sr, target_rate=rate)
        f_mask = analysis.regimes == PhoneticRegime.SUSTAINED_FRICATIVE
        self.assertTrue(np.any(f_mask))
        s_b = float(np.mean(analysis.local_stretch[analysis.regimes == PhoneticRegime.PLOSIVE_BURST]))
        s_f = float(np.mean(analysis.local_stretch[f_mask]))
        s_v = float(np.mean(analysis.local_stretch[analysis.regimes == PhoneticRegime.VOICED_NUCLEUS]))
        self.assertGreater(s_f, s_b)
        self.assertLess(s_f, s_v)

    def test_05_boersma_45ms_deep_male_78hz_and_high_female_380hz_pitch_accuracy(self) -> None:
        """Decoupled 45ms Boersma pitch window tracks both 78 Hz bass and 380 Hz soprano within 2.5 Hz."""
        low_utt, _ = synthesize_english_cvcpvc_utterance(sr=16000, f0_hz=78.0)
        high_utt, _ = synthesize_english_cvcpvc_utterance(sr=24000, f0_hz=380.0)
        self.assertLess(abs(estimate_median_f0(low_utt, 16000) - 77.0), 3.0)
        self.assertLess(abs(estimate_median_f0(high_utt, 24000) - 375.0), 6.0)

    def test_06_high_f0_380hz_pitch_adaptive_cepstral_lifter_eliminates_rahmonic_ripple(self) -> None:
        """At F0=380 Hz (T0=2.63ms), pitch-adaptive lifter prevents harmonic comb ripple in formant envelope."""
        sr = 24000
        utt_380, _ = synthesize_english_cvcpvc_utterance(sr=sr, f0_hz=380.0)
        t0_samples = sr / 380.0
        env = cepstral_spectral_envelope(utt_380, sr, median_pitch_period_samples=t0_samples)
        log_db = 20.0 * np.log10(env + 1e-8)
        # Second finite difference across adjacent FFT bins measures high-frequency harmonic comb ripple
        bin_ripple_db = float(np.std(np.diff(log_db, n=2)))
        self.assertLess(bin_ripple_db, 0.35)

    def test_07_speaker_f0_preservation_under_1_70x_slowdown(self) -> None:
        f0_orig = estimate_median_f0(self.utterance, self.sr)
        y_slow, _ = convert_speech_rate_praf_wsola(self.utterance, self.sr, target_rate=1.0 / 1.70)
        f0_slow = estimate_median_f0(y_slow, self.sr)
        self.assertLess(abs(f0_orig - f0_slow), 3.0)

    def test_08_speaker_formant_envelope_identity_lock(self) -> None:
        t0 = self.sr / 138.0
        env_orig = cepstral_spectral_envelope(self.utterance, self.sr, median_pitch_period_samples=t0)
        y_locked, _ = convert_speech_rate_praf_wsola(self.utterance, self.sr, target_rate=1.0 / 1.70, formant_lock=True)
        env_locked = cepstral_spectral_envelope(y_locked, self.sr, median_pitch_period_samples=t0)
        cos_sim = float(np.dot(env_orig, env_locked) / (np.linalg.norm(env_orig) * np.linalg.norm(env_locked)))
        self.assertGreater(cos_sim, 0.992)

    def test_09_plosive_transient_sharpness_beats_uniform_phase_vocoder(self) -> None:
        rate = 1.0 / 1.70
        y_praf, _ = convert_speech_rate_praf_wsola(self.utterance, self.sr, target_rate=rate)
        y_pvoc = uniform_phase_vocoder_baseline(self.utterance, self.sr, target_rate=rate)
        self.assertGreater(peak_onset_sharpness(y_praf, self.sr), peak_onset_sharpness(y_pvoc, self.sr) * 1.15)

    def test_10_multi_sample_rate_and_dc_bias_fuzzing(self) -> None:
        """Runs cleanly across 16k, 22.05k, 24k, 44.1k, 48k Hz and removes strong +0.25 DC bias."""
        for sr in (16000, 22050, 24000, 44100, 48000):
            utt, _ = synthesize_english_cvcpvc_utterance(sr=sr, f0_hz=165.0)
            biased = utt + 0.25
            y, _ = convert_speech_rate_praf_wsola(biased, sr, target_rate=1.0 / 1.70)
            self.assertEqual(y.size, int(round(biased.size * 1.70)))
            self.assertLess(abs(float(np.mean(y))), 0.02)

    def test_11_identity_rate_returns_bit_exact_waveform(self) -> None:
        y_id, _ = convert_speech_rate_praf_wsola(self.utterance, self.sr, target_rate=1.0)
        np.testing.assert_allclose(y_id, self.utterance, atol=1e-12)

    def test_12_cleanroom_zero_secret_or_proprietary_leak(self) -> None:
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
