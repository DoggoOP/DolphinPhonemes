# Repository Guidelines

## Project Structure & Data
- Repository root contains `Whistle_Signals/` (code + audio) and notebook `Dolphin Code Continuation .nb`.
- `Whistle_Signals/` holds timestamped folders of 192 kHz `.wav` captures plus reusable artifacts (`noise*.wav`, `snr_results.csv`, Excel summaries) and analysis scripts (`calcolaSNR*.py`, `new_snr.py`).
- Unzip IEEE DataPort archives directly into this tree to retain whistle/chirp labels, and stash any >10 MB derivatives outside Git.

## Build, Test, and Development Commands
- Install DSP dependencies: `python3 -m pip install numpy pandas scipy tqdm`.
- Core pipelines (run from `Whistle_Signals/`):
```
python3 calcolaSNR.py            # baseline mean-power SNR -> snr_results.csv
python3 calcolaSNR_v2.py         # band-pass + peak SNR + FFT peak columns
python3 new_snr.py               # high-pass stats -> whistles_snr_stats.csv
```
- Wolfram notebooks follow the same folder logic; keep exported CSV/JSON files beside the scripts for diffing.

## Coding Style & Naming
- Follow PEP 8 (4 spaces, snake_case) and centralize filter constants (`LOWCUT_KHZ`, `EXPECTED_RATE`).
- When porting Wolfram code, mirror its pipeline (filter → pitch track → interpolation → segmentation) and add comments for math-heavy blocks.
- Maintain the `YYYYMMDD_HHMMSS_192` directory pattern; log when recordings deviate from 192 kHz or channel count.

## Dolphin Alphabet Research Workflow
- Current Wolfram pipeline: band-pass 4–22 kHz, `PitchRecognize`, linear interpolation, derivative-based zero crossings (dt=1 ms) to segment whistles, rescale each segment to 50 samples over normalized time, then extract slope/mean/range features.
- Rebuild the same flow in Python via `librosa`/`scipy.signal`, `numpy.interp`, and `scikit-learn` clustering (k-means/DBSCAN or HMM bundling) so 29 k segments map into ~40 phoneme classes; keep three-feature vectors for interpretability.
- Symbolize segments by snapping each feature triple to the nearest centroid, tally repeated symbol sequences (candidate “words”), and correlate with context labels once available.

## Advanced Modeling & Experimentation
- Fine-tune Google’s DolphinGemma (SoundStream tokenizer + 400 M param sequence model) on this corpus to auto-discover tokens and forecast continuations; compare its tokens with hand-crafted phonemes.
- Pre-train self-supervised embeddings (wav2vec-style) before clustering to gain pitch/time invariance, and explore reinforcement-learning or CHAT-style playback loops to validate hypothesized “words” via dolphin responses.
- Capture modeling parameters, centroid stats, and RL reward definitions in short notebooks under `docs/` or link them in PRs.

## Commit & Pull Request Guidelines
- Use action-style commit subjects (`Add DolphinGemma token export`) with bodies describing datasets touched and sample commands.
- PRs should summarize motivation, list tooling (Python/Wolfram versions, Gemma checkpoints), include representative spectrograms or CSV snippets, and flag new data dependencies or playback-study ethics.
