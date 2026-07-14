# FAD × MOS: Analyzing the Inconsistency Between Distribution Distance and Human Perception

An interactive analysis system that investigates the (mis)alignment between **FAD (Fréchet Audio Distance)** — a distribution-level metric — and **MOS (Mean Opinion Score)** — a human perceptual rating — across TTS systems.

## 🔬 Key Findings

Using `wav2vec2-base` embeddings with VCTK as the reference distribution:

| Metric | Value |
|--------|-------|
| Systems Analyzed | 86 |
| Pearson *r* | 0.0598 (p = 0.585) |
| Spearman *ρ* | −0.1813 (p = 0.095) |
| Detected Outliers | 1 (ESPnet-raw: FAD=8.13, MOS=4.46) |

**Conclusion**: FAD shows near-zero (or even slightly negative) correlation with human perception, indicating that distribution-level distance metrics can be fundamentally misleading for evaluating TTS quality.

## 📦 Dataset Preparation

This project requires two datasets that are **NOT included in this repo** due to their size. You must download them manually and place them in the `data/` directory.

### 1. BVCC (Blizzard/VCC/ESPnet MOS Dataset)

- **What**: 3,382 synthetic speech utterances from multiple TTS systems, with crowd-sourced MOS annotations
- **Source**: VoiceMOS Challenge 2022 (CodaLab)
- **Download**: [https://codalab.lisn.upsaclay.fr/competitions/695](https://codalab.lisn.upsaclay.fr/competitions/695)
  - Register on CodaLab, go to the **"Participate"** tab, and download the dataset
  - Or direct download from the organizers' page: [https://zenodo.org/records/6572573](https://zenodo.org/records/6572573)
- **Size**: ~500 MB
- **After download**, place files so the structure matches:
  ```
  data/
  └── bvcc/
      └── main/
          ├── DATA/
          │   ├── wav/               # 3,382 .wav files (16kHz mono)
          │   ├── mydata_system.csv  # System-level MOS scores
          │   └── sets/              # train/val/test splits with utterance-level MOS
          ├── secret_sys_mappings.txt # system_id → human-readable name
          ├── gather.scp
          └── README.txt
  ```

### 2. VCTK (CSTR VCTK Corpus)

- **What**: Natural speech recordings from 110 English speakers (used as the **reference distribution** for FAD computation)
- **Source**: University of Edinburgh CSTR
- **Download**: [https://datashare.ed.ac.uk/handle/10283/3443](https://datashare.ed.ac.uk/handle/10283/3443)
  - Click **"Download"** to get `VCTK-Corpus-0.92.zip`
  - Alternative mirror: [https://www.openslr.org/resources/100/](https://www.openslr.org/resources/100/)
- **Size**: ~11 GB (48kHz recordings; automatically resampled to 16kHz during processing)
- **After download**, place files so the structure matches:
  ```
  data/
  └── VCTK-Corpus/
      └── VCTK-Corpus/
          ├── wav48/           # Subdirectories per speaker (p225/, p226/, ...)
          │   ├── p225/
          │   │   ├── p225_001.wav
          │   │   └── ...
          │   └── ...
          ├── speaker-info.txt
          └── README
  ```

> **Note**: The system samples up to 20 utterances per speaker from VCTK to build the reference distribution, so you don't need to worry about its large size impacting computation time.

## 🚀 Quick Start

### 1. Create Environment

```bash
conda create -n fad python=3.11 -y
conda activate fad
pip install -r requirements.txt

# For GPU support (recommended, requires CUDA 12.1):
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. Download & Place Datasets

Follow the [Dataset Preparation](#-dataset-preparation) section above.

### 3. Run the Full Pipeline

```bash
python run_pipeline.py
```

This will:
1. **Extract embeddings** — `wav2vec2-base` features for all audio files (cached in `output/embeddings/`)
2. **Compute FAD** — Fréchet distance per BVCC system against VCTK reference
3. **Analyze correlations** — Pearson/Spearman between FAD and MOS, detect outliers
4. **Launch web app** — Interactive dashboard at `http://localhost:5000`

### Other Run Modes

```bash
python run_pipeline.py --compute   # Computation only, no web server
python run_pipeline.py --web       # Web server only (uses cached results)
```

## 🖥️ Web Dashboard Features

- **Scatter Plot**: FAD vs MOS for all 86+ TTS systems, with regression line and ±2σ outlier bands
- **Hover**: View system ID, real name, FAD and MOS scores
- **Click**: Select a system to see its detail panel
- **Detail Panel**: Lists all utterances with per-utterance MOS, with inline audio playback (HTML5 `<audio>`)
- **Outlier Highlighting**: Regression-residual-based outlier detection (|residual| > 2σ) marked in red

## 📁 Project Structure

```
fad-mos/
├── compute_embeddings.py   # wav2vec2-base feature extraction (BVCC + VCTK)
├── compute_fad.py          # Fréchet Audio Distance computation
├── compute_analysis.py     # Correlation analysis + outlier detection
├── app.py                  # Flask web server
├── run_pipeline.py         # One-click pipeline orchestration
├── requirements.txt
├── static/
│   ├── style.css           # Academic-style CSS (NeurIPS/ICASSP inspired)
│   └── app.js              # Plotly.js interactive frontend
├── templates/
│   └── index.html          # Web dashboard template
├── data/                   # ⚠️ NOT in repo — download manually
│   ├── bvcc/
│   └── VCTK-Corpus/
└── output/                 # Generated by pipeline (gitignored)
    ├── embeddings/         # Cached .npz embedding files
    ├── fad_scores.json
    ├── mos_scores.json
    ├── outliers.json
    └── correlation_report.txt
```

## 📐 Methodology

1. **Feature Extraction**: `facebook/wav2vec2-base` hidden states (768-dim), mean-pooled across time
2. **Reference Distribution**: VCTK natural speech (20 utterances × 110 speakers)
3. **FAD**: Fréchet distance between each BVCC system's embedding distribution and the VCTK reference
4. **Outlier Detection**: Linear regression of MOS ~ FAD, flag systems with |residual| > 2.0σ

## 📝 License

- **BVCC Dataset**: See original licenses in `data/bvcc/main/LICENSE*.txt`
- **VCTK Corpus**: Creative Commons Attribution 4.0 (CC BY 4.0)
- **This Project Code**: MIT License
