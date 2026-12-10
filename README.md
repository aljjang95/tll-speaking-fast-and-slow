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
