# ChloeDolphin Roadmap

This repository turns a raw archive of dolphin whistles into an analysis-ready codebase. Work is organized into explicit phases so contributors can pick up anywhere in the pipeline.

## Phase 0 – Environment & Data Intake
*Why?* Establish a reproducible workspace and verify raw audio so later phases have consistent inputs.
- **Data layout:** Place IEEE WAVs under `data/Whistle_Signals/`; store Wolfram outputs at `data/segments.csv` and `data/contours.json`.
- **Create env:**
  ```bash
  scripts/create_env.sh .venv
  source .venv/bin/activate
  ```
- **Install manually (if preferred):**
  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  ```
- **QC raw audio:**
  ```bash
  python3 scripts/validate_audio.py \
      --root data/Whistle_Signals \
      --output data/processed/audio_manifest.csv \
      --summary data/processed/audio_summary.json
  ```

## Phase 1 – Validation & Ingestion
*Why?* Ensure the Wolfram-derived metadata is sound before running heavier analysis.
- **Load segments (Python shell / notebook):**
  ```bash
  python3 - <<'PY'
from src.io.load_segments import load_segments, sanity_checks                                       
df = load_segments("data/segments.csv")     
sanity_checks(df) 
print(df.head()) 
PY
  ```
- **Load contours:**
  ```bash
  python3 - <<'PY'
from src.io.load_contours import load_contours
contours = load_contours("data/contours.json")
print(contours.shape)           # should be (num_segments, 50)
print(contours[0][:5])          # first few normalized values
PY
  ```
- **Notebook check:** Open `notebooks/03_motif_sequence_analysis.ipynb` (first cells) to visualize sample data.

### Optional: phoneme-inspired descriptors
*Why?* The 54-phoneme chart suggests distinct articulatory/melodic targets. These features align clustering with those hypotheses.
  ```bash
  python3 scripts/compute_phoneme_features.py \
      --segments data/segments.csv \
      --audio-root data/Whistle_Signals \
      --output data/processed/phoneme_features.parquet
  ```
Keep `models/phoneme_catalog.json` handy when labeling clusters (maps cluster IDs to chart names).

## Phase 2 – Clustering & Alphabet Discovery
*Why?* Cluster features/contours to define candidate dolphin “phonemes,” the foundation for all later steps.

- **Run clustering:**
  ```bash
  python3 scripts/run_clustering.py \
       --segments data/segments.csv \
       --contours data/contours.json \
       --feature-method hdbscan \
       --feature-min-cluster-size 50 \
       --contour-method hdbscan \
       --contour-min-cluster-size 50 \
       --contour-components 10 \
       --phoneme-features data/processed/phoneme_features.parquet
  ```
  (Swap `--feature-method kmeans --feature-min-cluster-size 30` as needed.)
- **Key outputs:** `data/interim/segment_clusters.csv`, `models/feature_clusters.joblib`, `models/contour_clusters.joblib`, `models/alphabet_summary.json`.
- **Inspect summary:** `cat models/alphabet_summary.json` (check cluster counts and sizes).
- **QC:** Inspect cluster sizes and warning counts in the summary before moving forward.

### Mapping clusters to the 54-phoneme catalog
1. Generate a template mapping file:
   ```bash
   python3 scripts/create_phoneme_mapping_template.py \
       --summary models/alphabet_summary.json \
       --output models/cluster_to_phoneme_template.json
   ```
   Fill each `phoneme_id` with an entry from `models/phoneme_catalog.json` (which mirrors the chart you provided) and rename to `models/cluster_to_phoneme.json`.
2. Inspect clusters while labeling:
   ```bash
   python3 scripts/inspect_cluster_examples.py \
       --clusters data/interim/segment_clusters.csv \
       --cluster-id 7 --num-samples 10
   ```
   Use the clip/segment info to open spectrograms (via notebook or audio player) and decide which phoneme entry fits best. Repeat for all cluster ids.
3. Once the mapping is complete, you can join it back into `segment_clusters.csv` or `sequences.jsonl` to operate directly on phoneme names instead of numeric cluster IDs.

## Phase 3 – Symbolization & Sequence Mining
*Why?* Translate cluster IDs into readable symbols and mine recurring motifs that hint at dolphin “words.”
- **Build sequences / motifs:**
  ```bash
  python3 scripts/build_sequences.py \
      --input data/interim/segment_clusters.csv \
      --output data/interim/sequences.jsonl \
      --motifs data/interim/sequence_counts.csv \
      --ngram-min 2 --ngram-max 5 \
      --min-length 5 \
      --min-unique 2
  ```
  - **Notebook review:** Launch `jupyter notebook` → `notebooks/03_motif_sequence_analysis.ipynb` to view top motifs, Zipf plot, timelines, and spectrogram overlays.

## Phase 4 – Pretrained Embeddings
*Why?* Use large audio models (wav2vec2/HuBERT) to capture subtler acoustic structure than handcrafted features.

- **Extract embeddings:**
  ```bash
  python3 scripts/extract_embeddings.py \
      --segments data/segments.csv \
      --audio-root data/Whistle_Signals \
      --model-name facebook/wav2vec2-base-960h \
      --device cpu \
      --output data/processed/segment_embeddings.npy \
      --index data/processed/segment_embeddings_index.csv
  ```
- **Cluster embeddings:**
  ```bash
  python3 scripts/cluster_embeddings.py \
      --embeddings data/processed/segment_embeddings.npy \
      --index data/processed/segment_embeddings_index.csv \
      --method hdbscan \
      --min-cluster-size 50
  ```
- **Compare:** Join `data/interim/embedding_clusters.csv` with `segment_clusters.csv` in a notebook to see alignment. (Switch to `--method kmeans --k 40` if you need fixed cluster counts.)
- **Next steps:** Compare embedding clusters vs. feature clusters to see if pretrained models discover new “phonemes.”

## Phase 5 – Sequence Modeling
*Why?* Check whether the alphabet exhibits language-like structure via predictive modeling.

- **Train transformer:**
  ```bash
  python3 scripts/train_sequence_model.py \
      --sequences data/interim/sequences.jsonl \
      --epochs 20 \
      --batch-size 256 \
      --block-size 128 \
      --dropout 0.3 \
      --weight-decay 1e-2 \
      --device cpu
  ```
  Adjust `--lr`, `--dropout`, etc., inside the script as needed; best checkpoint saved to `models/sequence_model.pt`.
- **Evaluate:**
  ```bash
  python3 scripts/evaluate_sequence_model.py \
      --sequences data/interim/sequences.jsonl \
      --model models/sequence_model.pt \
      --vocab models/sequence_vocab.json \
      --top-k 20
  ```
- **Interpret:** Use the “surprising transitions” output to prioritize motifs for manual review or playback experiments.

## Phase 6 – (Planned) RL & Interactive Experiments
*Why?* Ultimately validate alphabet hypotheses through interactive experiments (simulated or real dolphins).
- **Simulator:** Prototype agents in `src/rl/` (TBD) that emit symbol sequences and get rewards for hitting target motifs or grammar-compliant phrases.
- **Playback linkage:** Integrate clustered symbols with CHAT-style playback experiments to validate meanings and refine rewards.
- **Field notes:** Document hardware setups, ethical approvals, and response metrics in future `docs/rl_playback.md`.

## Supporting Assets
- **AGENTS.md:** Contributor guide summarizing project structure, coding style, and research context.
- **notebooks/**: Ad-hoc analyses (motifs, clustering QC, embedding comparisons); keep each notebook focused and reference datasets/parameters used.
- **scripts/**: CLI entry points. Run with `.venv` active and consider `--help` for options on every script.

## Suggested Workflow
1. Validate new data (Phase 0→1) after every Wolfram export or dataset addition.
2. Rerun clustering (Phase 2) when feature definitions or segmentations change.
3. Refresh symbols/sequences (Phase 3) before motif studies or sequence modeling.
4. Update embeddings (Phase 4) if you add audio models or expand the dataset.
5. Retrain sequence models (Phase 5) whenever alphabets or sequences shift significantly; log hyperparameters and losses.
6. Only tackle Phase 6 after the alphabet + sequence model stabilize and you have a clear experimental design.

Following this roadmap keeps the dolphin alphabet research reproducible across tools (Wolfram + Python) and ready for future deep-learning and RL extensions.
