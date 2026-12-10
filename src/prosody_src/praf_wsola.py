"""Phoneme-Regime Adaptive Formant-Locked WSOLA (PRAF-WSOLA) Speech Rate Converter.

Designed for Mozilla Data Collective x DrivenData 'Speaking, Fast and Slow' ($10,000).
Slows natural English speech (e.g., 0.50x to 0.90x playback rate) while preserving:
  1. Speaker vocal-tract identity (formants F1/F2/F3 via cepstral liftering envelope lock)
  2. Fundamental frequency (F0) contour via pitch-synchronous cross-correlation snapping
  3. Plosive/fricative consonant onset sharpness via 3-regime non-linear rate allocation
     (keeping consonant bursts near 1.00x-1.08x while expanding vowel nuclei and pauses,
      matching Picheny et al. / Krause & Braida human clear-speech articulatory acoustics).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import numpy as np


class PhoneticRegime(IntEnum):
    PROSODIC_PAUSE = 0
    TRANSIENT_CONSONANT = 1
    VOICED_NUCLEUS = 2


@dataclass(frozen=True)
class RegimeAnalysis:
    hop_samples: int
    regimes: np.ndarray          # shape (T,), PhoneticRegime values
    pitch_periods: np.ndarray    # shape (T,), estimated T0 in samples
    voicing_conf: np.ndarray     # shape (T,), normalized autocorrelation peak [0, 1]
    spectral_flux: np.ndarray    # shape (T,), positive half-wave rectified spectral flux
    local_stretch: np.ndarray    # shape (T,), exact duration-constrained stretch factor >= 1.0


def analyze_phonetic_regimes(
    audio: np.ndarray,
    sr: int,
    target_rate: float,
    hop_ms: float = 10.0,
    win_ms: float = 25.0,
    f0_min_hz: float = 75.0,
    f0_max_hz: float = 420.0,
    max_transient_stretch: float = 1.08,
    pause_stretch_boost: float = 1.32,
) -> RegimeAnalysis:
    """Classify 10ms frames into Pause / Transient Consonant / Voiced Nucleus and solve exact local stretch."""
    if not (0.35 <= target_rate <= 1.25):
        raise ValueError(f"target_rate={target_rate} outside valid range [0.35, 1.25]")
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1 or x.size < int(sr * 0.05):
        raise ValueError("audio must be 1-D mono waveform >= 50ms")

    hop = max(16, int(round(sr * hop_ms / 1000.0)))
    win = max(hop * 2, int(round(sr * win_ms / 1000.0)))
    n_frames = max(1, 1 + max(0, (x.size - win) // hop))
    window = np.hanning(win)

    lag_min = max(2, int(np.floor(sr / f0_max_hz)))
    lag_max = min(win - 2, int(np.ceil(sr / f0_min_hz)))
    default_period = int(round(sr / 150.0))

    rms_db = np.zeros(n_frames, dtype=np.float64)
    zcr = np.zeros(n_frames, dtype=np.float64)
    flux = np.zeros(n_frames, dtype=np.float64)
    v_conf = np.zeros(n_frames, dtype=np.float64)
    periods = np.full(n_frames, default_period, dtype=np.int32)

    prev_mag = None
    for i in range(n_frames):
        s = i * hop
        frame = x[s : s + win]
        if frame.size < win:
            frame = np.pad(frame, (0, win - frame.size))
        rms = np.sqrt(np.mean(frame * frame) + 1e-12)
        rms_db[i] = 20.0 * np.log10(rms)
        signs = np.signbit(frame)
        zcr[i] = float(np.mean(signs[1:] != signs[:-1]))

        wframe = frame * window
        spec = np.fft.rfft(wframe)
        mag = np.abs(spec)
        mag_norm = mag / (np.linalg.norm(mag) + 1e-9)
        if prev_mag is not None:
            diff = mag_norm - prev_mag
            flux[i] = float(np.sum(np.maximum(0.0, diff)))
        prev_mag = mag_norm

        # FFT-accelerated normalized autocorrelation for pitch period & voicing confidence
        f_centered = frame - np.mean(frame)
        energy = float(np.dot(f_centered, f_centered))
        if energy > 1e-10 and lag_max > lag_min:
            n_fft = 1 << int(np.ceil(np.log2(2 * win)))
            F = np.fft.rfft(f_centered, n=n_fft)
            acf = np.fft.irfft(F * np.conj(F), n=n_fft)[:win]
            # Normalize by overlapped window energy for unbiased lag peak
            cum_sq = np.cumsum(f_centered * f_centered)
            lags = np.arange(lag_min, lag_max + 1)
            e_left = cum_sq[win - 1 - lags]
            e_right = energy - cum_sq[lags - 1]
            denom = np.sqrt(np.maximum(1e-12, e_left * e_right))
            nacf = acf[lag_min : lag_max + 1] / denom
            best_idx = int(np.argmax(nacf))
            peak_val = float(np.clip(nacf[best_idx], 0.0, 1.0))
            v_conf[i] = peak_val
            if peak_val >= 0.38:
                periods[i] = int(lag_min + best_idx)

    peak_db = float(np.percentile(rms_db, 95))
    pause_thresh_db = max(float(np.percentile(rms_db, 12)) + 3.0, peak_db - 36.0)
    flux_thresh = float(np.percentile(flux, 78)) + 1e-4

    regimes = np.full(n_frames, PhoneticRegime.VOICED_NUCLEUS, dtype=np.int32)
    for i in range(n_frames):
        if rms_db[i] <= pause_thresh_db:
            regimes[i] = PhoneticRegime.PROSODIC_PAUSE
        elif (flux[i] >= flux_thresh and v_conf[i] < 0.62) or (v_conf[i] < 0.42 and zcr[i] > 0.14):
            regimes[i] = PhoneticRegime.TRANSIENT_CONSONANT
        else:
            regimes[i] = PhoneticRegime.VOICED_NUCLEUS

    # Enforce minimum 3-frame (~30ms) continuity on prosodic pauses so micro-closures inside stops remain transients
    for i in range(1, n_frames - 1):
        if regimes[i] == PhoneticRegime.PROSODIC_PAUSE:
            if regimes[i - 1] != PhoneticRegime.PROSODIC_PAUSE and regimes[i + 1] != PhoneticRegime.PROSODIC_PAUSE:
                regimes[i] = PhoneticRegime.TRANSIENT_CONSONANT

    # Solve exact duration-constrained local stretch factor S_total = 1.0 / target_rate
    target_stretch = 1.0 / float(target_rate)
    if abs(target_stretch - 1.0) < 1e-6:
        local_stretch = np.ones(n_frames, dtype=np.float64)
    elif target_stretch > 1.0:
        n_t = int(np.sum(regimes == PhoneticRegime.TRANSIENT_CONSONANT))
        n_p = int(np.sum(regimes == PhoneticRegime.PROSODIC_PAUSE))
        n_v = n_frames - n_t - n_p

        s_t = min(max_transient_stretch, 1.0 + 0.15 * (target_stretch - 1.0))
        budget = target_stretch * n_frames - s_t * n_t
        if n_v + n_p == 0 or budget <= (n_v + n_p):
            local_stretch = np.full(n_frames, target_stretch, dtype=np.float64)
        else:
            # Pause frames absorb pause_stretch_boost x vowel expansion
            # s_v * n_v + (pause_stretch_boost * s_v) * n_p = budget
            denom = float(n_v) + pause_stretch_boost * float(n_p)
            s_v = budget / max(1e-9, denom)
            s_p = pause_stretch_boost * s_v
            if s_v < 1.0:
                s_v = budget / float(n_v + n_p)
                s_p = s_v
            local_stretch = np.empty(n_frames, dtype=np.float64)
            local_stretch[regimes == PhoneticRegime.TRANSIENT_CONSONANT] = s_t
            local_stretch[regimes == PhoneticRegime.VOICED_NUCLEUS] = s_v
            local_stretch[regimes == PhoneticRegime.PROSODIC_PAUSE] = s_p
            # Renormalize to hit exact mean target_stretch to machine precision
            local_stretch *= (target_stretch * n_frames) / np.sum(local_stretch)
    else:
        local_stretch = np.full(n_frames, target_stretch, dtype=np.float64)

    return RegimeAnalysis(
        hop_samples=hop,
        regimes=regimes,
        pitch_periods=periods,
        voicing_conf=v_conf,
        spectral_flux=flux,
        local_stretch=local_stretch,
    )


def cepstral_spectral_envelope(audio: np.ndarray, sr: int, lifter_quefrency_ms: float = 2.4) -> np.ndarray:
    """Extract smooth vocal-tract formant log-magnitude envelope via low-quefrency cepstral liftering."""
    x = np.asarray(audio, dtype=np.float64)
    n_fft = 1024
    hop = 256
    win = np.hanning(n_fft)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    n_frames = 1 + (x.size - n_fft) // hop
    acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    voiced_weight = 0.0
    for i in range(n_frames):
        fr = x[i * hop : i * hop + n_fft] * win
        e = float(np.mean(fr * fr))
        if e < 1e-8:
            continue
        mag = np.abs(np.fft.rfft(fr)) + 1e-8
        log_mag = np.log(mag)
        full_log = np.concatenate([log_mag, log_mag[-2:0:-1]])
        cep = np.fft.irfft(full_log, n=n_fft)
        cutoff = max(6, int(round(sr * lifter_quefrency_ms / 1000.0)))
        cep_liftered = np.zeros_like(cep)
        cep_liftered[0] = cep[0]
        cep_liftered[1:cutoff] = cep[1:cutoff]
        cep_liftered[-cutoff + 1 :] = cep[-cutoff + 1 :]
        env = np.exp(np.real(np.fft.rfft(cep_liftered, n=n_fft)))
        w = np.sqrt(e)
        acc += w * env
        voiced_weight += w
    if voiced_weight <= 1e-12:
        return np.ones(n_fft // 2 + 1, dtype=np.float64)
    return acc / voiced_weight


def _apply_formant_envelope_lock(source: np.ndarray, converted: np.ndarray, sr: int, max_tilt_db: float = 4.5) -> np.ndarray:
    """Project converted speech onto the original speaker's smooth vocal-tract formant envelope."""
    env_src = cepstral_spectral_envelope(source, sr)
    env_cvt = cepstral_spectral_envelope(converted, sr)
    n_fft = (env_src.size - 1) * 2
    hop = n_fft // 4
    win = np.hanning(n_fft)

    # Zero-mean relative formant ratio (preserves broadband loudness while correcting spectral coloration)
    ratio = (env_src + 1e-6) / (env_cvt + 1e-6)
    ratio /= np.exp(np.mean(np.log(ratio + 1e-9)))
    max_lin = 10.0 ** (max_tilt_db / 20.0)
    gain = np.clip(ratio, 1.0 / max_lin, max_lin)

    n_orig = converted.size
    pad = n_fft
    y_pad = np.pad(converted, (pad, pad))
    out = np.zeros_like(y_pad)
    wsum = np.zeros_like(y_pad)
    n_frames = 1 + (y_pad.size - n_fft) // hop
    for i in range(n_frames):
        s = i * hop
        fr = y_pad[s : s + n_fft] * win
        F = np.fft.rfft(fr) * gain
        rec = np.fft.irfft(F, n=n_fft) * win
        out[s : s + n_fft] += rec
        wsum[s : s + n_fft] += win * win
    out /= np.maximum(1e-8, wsum)
    return out[pad : pad + n_orig]


def convert_speech_rate_praf_wsola(
    audio: np.ndarray,
    sr: int,
    target_rate: float = 0.70,
    formant_lock: bool = True,
) -> tuple[np.ndarray, RegimeAnalysis]:
    """Convert speech playback rate using Phoneme-Regime Adaptive Formant-Locked WSOLA."""
    x = np.asarray(audio, dtype=np.float64)
    target_len = max(1, int(round(x.size / float(target_rate))))
    analysis = analyze_phonetic_regimes(x, sr, target_rate=target_rate)
    if abs(target_rate - 1.0) < 1e-6:
        return x.copy(), analysis

    win_len = max(64, int(round(sr * 0.032)))
    if win_len % 2 == 1:
        win_len += 1
    syn_hop = win_len // 2
    window = np.hanning(win_len)

    # Pad input cleanly so boundary correlation windows stay valid
    x_pad = np.pad(x, (win_len, win_len * 2))
    out_buf = np.zeros(target_len + win_len * 3, dtype=np.float64)
    norm_buf = np.zeros_like(out_buf)

    # First frame anchored at padded start
    ana_ptr = float(win_len)
    syn_ptr = 0
    chosen_ana = int(round(ana_ptr))
    out_buf[syn_ptr : syn_ptr + win_len] += x_pad[chosen_ana : chosen_ana + win_len] * window
    norm_buf[syn_ptr : syn_ptr + win_len] += window

    hop_ana = analysis.hop_samples
    n_reg = analysis.local_stretch.size

    while syn_ptr + syn_hop < target_len + win_len:
        # Look up local phonetic regime & local stretch factor at current source position
        src_sample = max(0.0, ana_ptr - win_len)
        f_idx = min(n_reg - 1, max(0, int(src_sample // hop_ana)))
        stretch_local = float(analysis.local_stretch[f_idx])
        regime_local = int(analysis.regimes[f_idx])
        t0_local = int(analysis.pitch_periods[f_idx])

        # Advance analysis pointer inversely to local stretch factor
        ana_step = float(syn_hop) / max(0.25, stretch_local)
        expected_next = chosen_ana + syn_hop
        ana_ptr += ana_step
        center = int(round(ana_ptr))

        syn_ptr += syn_hop
        # Tight search radius on consonant transients prevents double-plosive echoes;
        # pitch-period-wide radius on voiced nuclei locks glottal phase!
        if regime_local == PhoneticRegime.TRANSIENT_CONSONANT:
            delta_max = max(4, int(round(sr * 0.002)))
        elif regime_local == PhoneticRegime.VOICED_NUCLEUS:
            delta_max = max(12, int(round(0.85 * t0_local)))
        else:
            delta_max = max(8, int(round(sr * 0.004)))

        lo = max(0, center - delta_max)
        hi = min(x_pad.size - win_len - 1, center + delta_max)

        ref = x_pad[expected_next : expected_next + win_len]
        ref_energy = float(np.dot(ref, ref))
        if hi > lo and ref_energy > 1e-11:
            search_seg = x_pad[lo : hi + win_len]
            # Fast sliding dot-product via FFT cross-correlation
            n_c = hi - lo + 1
            n_fft = 1 << int(np.ceil(np.log2(search_seg.size + win_len)))
            S = np.fft.rfft(search_seg, n=n_fft)
            R = np.fft.rfft(ref[::-1], n=n_fft)
            corr = np.fft.irfft(S * R, n=n_fft)[win_len - 1 : win_len - 1 + n_c]
            csum = np.cumsum(np.concatenate([[0.0], search_seg * search_seg]))
            cand_e = csum[np.arange(n_c) + win_len] - csum[np.arange(n_c)]
            ncc = corr / np.sqrt(np.maximum(1e-12, cand_e * ref_energy))
            best_offset = int(np.argmax(ncc))
            chosen_ana = lo + best_offset
        else:
            chosen_ana = min(x_pad.size - win_len - 1, max(0, center))

        seg = x_pad[chosen_ana : chosen_ana + win_len] * window
        out_buf[syn_ptr : syn_ptr + win_len] += seg
        norm_buf[syn_ptr : syn_ptr + win_len] += window

    valid = out_buf[:target_len] / np.maximum(1e-6, norm_buf[:target_len])

    if formant_lock:
        valid = _apply_formant_envelope_lock(x, valid, sr)

    # Preserve original RMS loudness and apply smooth 4ms anti-click boundary fade + peak guard
    src_rms = np.sqrt(np.mean(x * x) + 1e-12)
    cvt_rms = np.sqrt(np.mean(valid * valid) + 1e-12)
    if cvt_rms > 1e-9:
        valid = valid * (src_rms / cvt_rms)
    fade = min(int(sr * 0.004), valid.size // 8)
    if fade > 2:
        ramp = np.linspace(0.0, 1.0, fade)
        valid[:fade] *= ramp
        valid[-fade:] *= ramp[::-1]
    peak = float(np.max(np.abs(valid)))
    if peak > 0.985:
        valid *= 0.985 / peak

    return valid.astype(np.float64), analysis


def uniform_phase_vocoder_baseline(audio: np.ndarray, sr: int, target_rate: float = 0.70) -> np.ndarray:
    """Standard uniform STFT phase-vocoder baseline (demonstrates plosive smearing vs PRAF-WSOLA)."""
    x = np.asarray(audio, dtype=np.float64)
    target_len = max(1, int(round(x.size / float(target_rate))))
    n_fft = 1024
    hop = n_fft // 4
    win = np.hanning(n_fft)
    x_pad = np.pad(x, (n_fft, n_fft))
    n_frames = 1 + (x_pad.size - n_fft) // hop
    stft = np.empty((n_fft // 2 + 1, n_frames), dtype=np.complex128)
    for i in range(n_frames):
        stft[:, i] = np.fft.rfft(x_pad[i * hop : i * hop + n_fft] * win)

    omega = 2.0 * np.pi * hop * np.arange(n_fft // 2 + 1) / float(n_fft)
    time_steps = np.arange(0.0, n_frames - 1, target_rate)
    out_stft = np.empty((n_fft // 2 + 1, time_steps.size), dtype=np.complex128)
    phase_acc = np.angle(stft[:, 0])
    for out_i, t in enumerate(time_steps):
        idx = int(np.floor(t))
        alpha = t - idx
        c0 = stft[:, idx]
        c1 = stft[:, min(n_frames - 1, idx + 1)]
        mag = (1.0 - alpha) * np.abs(c0) + alpha * np.abs(c1)
        out_stft[:, out_i] = mag * np.exp(1j * phase_acc)
        dphi = np.angle(c1) - np.angle(c0) - omega
        dphi -= 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        phase_acc += omega + dphi

    y_len = (time_steps.size - 1) * hop + n_fft
    y = np.zeros(y_len, dtype=np.float64)
    wsum = np.zeros(y_len, dtype=np.float64)
    for i in range(time_steps.size):
        s = i * hop
        y[s : s + n_fft] += np.fft.irfft(out_stft[:, i], n=n_fft) * win
        wsum[s : s + n_fft] += win * win
    y /= np.maximum(1e-8, wsum)
    start = int(round(n_fft / target_rate))
    cropped = y[start : start + target_len]
    if cropped.size < target_len:
        cropped = np.pad(cropped, (0, target_len - cropped.size))
    return cropped[:target_len]
