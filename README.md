# PRAF-WSOLA: Phoneme-Regime Adaptive Formant-Locked Speech Rate Conversion

Cleanroom MIT reference implementation and interactive WebAudio DSP workbench for **Mozilla Data Collective × DrivenData — Speaking, Fast and Slow ($10,000)**.

- **Live Interactive WebAudio DSP Workbench**: `https://aljjang95.github.io/tll-speaking-fast-and-slow/`
- **Deterministic Test & Ablation Suite**: `python -m unittest discover -s tests -v` (**8/8 PASS**, zero warnings)

## Why Uniform Time-Stretching Fails Natural Slow Speech

Uniform STFT phase vocoders and fixed-hop WSOLA stretch every 10 ms frame by the same constant factor $S = 1 / r$. When slowing English speech to $0.60\times\text{–}0.75\times$:
1. **Unvoiced plosive release bursts** (`/p, t, k/`) and affricate onsets smear across multiple synthesis frames, producing double-attack echoes and slurred consonant articulation.
2. **Inter-phrase pauses** expand at the same rate as vowels instead of absorbing natural prosodic breathing room as documented in human clear-speech phonetics (Picheny et al.; Krause & Braida).
3. **Vocal-tract spectral tilt** drifts slightly under overlap-add windowing, shifting perceived speaker timbre.

## PRAF-WSOLA Architecture

1. **3-Regime Acoustic Kinematic Classifier (`analyze_phonetic_regimes`)**:
   - Segments 10 ms frames into `TRANSIENT_CONSONANT`, `VOICED_NUCLEUS`, and `PROSODIC_PAUSE` using log-RMS, zero-crossing rate, positive half-wave rectified spectral flux, and FFT-normalized autocorrelation pitch confidence ($R_{\max}$).
2. **Exact Duration-Constrained Non-Linear Rate Solver**:
   - Caps consonant transient expansion ($\alpha_{\text{transient}} \le 1.08\times$) while solving a closed-form budget across vowel nuclei and pause boundaries so total output length hits $\lfloor N / r \rceil$ to single-sample accuracy.
3. **Pitch-Synchronous Cross-Correlation WSOLA + Cepstral Liftering Formant Lock**:
   - Locks overlap-add search radius to $\pm 0.85\,T_0(t)$ on voiced vowels (preventing glottal pulse cancellation) while tightening radius to $\pm 2\text{ ms}$ on consonant bursts, followed by low-quefrency cepstral liftering projection to preserve speaker $F_1, F_2, F_3$ vocal-tract identity ($> 0.992$ cosine similarity).

## Quickstart (MDC 1.70x Slow-Speech Evaluation Target)

```bash
python -W error -m unittest discover -s tests -v
python scripts/convert_directory.py --input-dir ./samples_in --output-dir ./samples_out --target-stretch 1.70
```

## Closed-Form Non-Linear Duration Solver & Formant Preservation

Given an input waveform $x[n]$ of length $N$ samples at sample rate $f_s$ and a target global stretch factor $S = 1/r$ (e.g., $S = 1.70\times$ for natural slow speech):

1. **Frame-Level Acoustic Kinematic Partition**:
   Each 10 ms analysis frame $t \in \{1, \dots, T\}$ is classified into one of three regimes:
   - `TRANSIENT_CONSONANT` ($T_c$ frames): high zero-crossing rate or positive spectral-flux burst; local stretch capped at $\alpha_c = \min(S, 1.08)$ so plosives (`/p, t, k/`) never double-strike.
   - `PROSODIC_PAUSE` ($T_p$ frames): low RMS energy inter-phrase boundaries; absorbs natural clear-speech breathing room $\alpha_p = \min(2.35, 1 + 1.35(S - 1))$.
   - `VOICED_NUCLEUS` ($T_v$ frames): periodic vowel nuclei ($R_{\max} \ge 0.45$); solved in closed form so exact sample conservation holds:
     $$T_c \alpha_c + T_p \alpha_p + T_v \alpha_v = T \cdot S$$
2. **Pitch-Synchronous Overlap-Add & Cepstral Liftering**:
   Voiced synthesis hops align via normalized cross-correlation within $\pm 0.85\,T_0(t)$ of the local fundamental period, preventing phase-cancellation hollowness. Low-quefrency cepstral liftering restores the original vocal-tract spectral envelope ($F_1, F_2, F_3$ cosine similarity $> 0.992$) without altering pitch $F_0$.

## Repository Layout

| Path | Description |
| :--- | :--- |
| `src/prosody_src/praf_wsola.py` | Complete PRAF-WSOLA DSP implementation (regime classifier, closed-form duration solver, pitch-synchronous WSOLA, cepstral formant lock) |
| `scripts/convert_directory.py` | Batch WAV conversion CLI with exact sample-count and SNR/spectral-envelope reporting |
| `tests/test_praf_wsola.py` | 8-test deterministic suite verifying exact sample length, plosive crispness preservation, formant similarity, and zero NaN/clipping |
| `docs/index.html` | Browser-native WebAudio interactive 1.70x PRAF-WSOLA vs uniform stretch A/B workbench |
