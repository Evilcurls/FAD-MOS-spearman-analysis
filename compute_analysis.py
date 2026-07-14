"""
compute_analysis.py
===================
Combine FAD scores with MOS scores, compute correlations, detect outliers.

Outlier method: regression residual (Method A)
- Fit linear regression: MOS ~ FAD
- Compute residuals
- Mark points with |residual| > 2σ as outliers
"""

import json
import csv
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

OUTPUT_DIR = Path("output")
BVCC_SYSTEM_CSV = Path("data/bvcc/main/DATA/mydata_system.csv")
SYS_MAPPING_FILE = Path("data/bvcc/main/secret_sys_mappings.txt")
MOS_LIST_FILES = [
    Path("data/bvcc/main/DATA/sets/train_mos_list.txt"),
    Path("data/bvcc/main/DATA/sets/val_mos_list.txt"),
    Path("data/bvcc/main/DATA/sets/test_mos_list.txt"),
]
OUTLIER_SIGMA = 2.0


def load_system_mos():
    """Load system-level MOS from mydata_system.csv."""
    mos = {}
    with open(BVCC_SYSTEM_CSV, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mos[row["system_ID"]] = float(row["mean"])
    print(f"[INFO] Loaded MOS for {len(mos)} systems")
    return mos


def load_system_mappings():
    """Load secret system ID → real name mappings."""
    mappings = {}
    with open(SYS_MAPPING_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split("\t")
                if len(parts) == 2:
                    mappings[parts[0]] = parts[1]
    return mappings


def load_utterance_mos():
    """Load per-utterance MOS from all mos_list files."""
    utt_mos = {}
    for fpath in MOS_LIST_FILES:
        if fpath.exists():
            with open(fpath, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split(",")
                        if len(parts) == 2:
                            utt_mos[parts[0]] = float(parts[1])
    print(f"[INFO] Loaded MOS for {len(utt_mos)} utterances")
    return utt_mos


def load_fad_scores():
    """Load FAD scores from output/fad_scores.json."""
    with open(OUTPUT_DIR / "fad_scores.json", "r") as f:
        return json.load(f)


def detect_outliers(fad_values, mos_values, sigma_threshold=OUTLIER_SIGMA):
    """Detect outliers using linear regression residuals."""
    fad_arr = np.array(fad_values)
    mos_arr = np.array(mos_values)

    # Fit linear regression: MOS = a * FAD + b
    coeffs = np.polyfit(fad_arr, mos_arr, 1)
    predicted = np.polyval(coeffs, fad_arr)
    residuals = mos_arr - predicted
    std_residual = np.std(residuals)

    is_outlier = np.abs(residuals) > sigma_threshold * std_residual

    return {
        "is_outlier": is_outlier.tolist(),
        "residuals": residuals.tolist(),
        "regression_slope": float(coeffs[0]),
        "regression_intercept": float(coeffs[1]),
        "residual_std": float(std_residual),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    system_mos = load_system_mos()
    fad_scores = load_fad_scores()
    sys_mappings = load_system_mappings()
    utt_mos = load_utterance_mos()

    # Merge: only systems with both FAD and MOS
    common_systems = sorted(set(system_mos.keys()) & set(fad_scores.keys()))
    print(f"[INFO] {len(common_systems)} systems have both FAD and MOS scores")

    sys_ids = []
    fad_values = []
    mos_values = []
    for sys_id in common_systems:
        sys_ids.append(sys_id)
        fad_values.append(fad_scores[sys_id]["fad"])
        mos_values.append(system_mos[sys_id])

    # Compute correlations
    pearson_r, pearson_p = pearsonr(fad_values, mos_values)
    spearman_r, spearman_p = spearmanr(fad_values, mos_values)
    print(f"\n[CORRELATION]")
    print(f"  Pearson r  = {pearson_r:.4f} (p={pearson_p:.2e})")
    print(f"  Spearman ρ = {spearman_r:.4f} (p={spearman_p:.2e})")

    # Detect outliers
    outlier_result = detect_outliers(fad_values, mos_values)
    outlier_systems = [sys_ids[i] for i, is_out in enumerate(outlier_result["is_outlier"]) if is_out]
    outlier_ratio = len(outlier_systems) / len(sys_ids) if sys_ids else 0.0
    print(f"\n[OUTLIERS]")
    print(f"  Outlier count: {len(outlier_systems)} / {len(sys_ids)}")
    print(f"  Outlier ratio: {outlier_ratio:.4f}")

    # ─── Save MOS scores ─────────────────────────────────────────────────
    mos_output = {}
    for sys_id in common_systems:
        # Collect utterance-level info for this system
        sys_utts = {k: v for k, v in utt_mos.items() if k.startswith(sys_id + "-")}
        mos_output[sys_id] = {
            "system_mos": system_mos[sys_id],
            "real_name": sys_mappings.get(sys_id, "unknown"),
            "n_utterances": fad_scores[sys_id]["n_utterances"],
            "utterances": {k: v for k, v in sorted(sys_utts.items())},
        }
    with open(OUTPUT_DIR / "mos_scores.json", "w") as f:
        json.dump(mos_output, f, indent=2)
    print(f"[INFO] Saved mos_scores.json")

    # ─── Save outliers ────────────────────────────────────────────────────
    outlier_output = {
        "method": "regression_residual",
        "sigma_threshold": OUTLIER_SIGMA,
        "outlier_ratio": outlier_ratio,
        "outlier_count": len(outlier_systems),
        "total_systems": len(sys_ids),
        "regression_slope": outlier_result["regression_slope"],
        "regression_intercept": outlier_result["regression_intercept"],
        "residual_std": outlier_result["residual_std"],
        "outlier_systems": outlier_systems,
        "per_system": {},
    }
    for i, sys_id in enumerate(sys_ids):
        outlier_output["per_system"][sys_id] = {
            "fad": fad_values[i],
            "mos": mos_values[i],
            "residual": outlier_result["residuals"][i],
            "is_outlier": outlier_result["is_outlier"][i],
            "real_name": sys_mappings.get(sys_id, "unknown"),
        }
    with open(OUTPUT_DIR / "outliers.json", "w") as f:
        json.dump(outlier_output, f, indent=2)
    print(f"[INFO] Saved outliers.json")

    # ─── Save correlation report ──────────────────────────────────────────
    report_lines = [
        "=" * 60,
        "FAD vs MOS Correlation Report",
        "=" * 60,
        "",
        f"Feature Extractor:    wav2vec2-base",
        f"Real Speech Ref:      VCTK",
        f"Generated Speech:     BVCC",
        f"Total Systems:        {len(sys_ids)}",
        "",
        "─── Correlation ───",
        f"Pearson r:            {pearson_r:.4f}  (p = {pearson_p:.2e})",
        f"Spearman ρ:           {spearman_r:.4f}  (p = {spearman_p:.2e})",
        "",
        "─── Regression ───",
        f"MOS = {outlier_result['regression_slope']:.4f} × FAD + {outlier_result['regression_intercept']:.4f}",
        f"Residual σ:           {outlier_result['residual_std']:.4f}",
        "",
        "─── Outlier Detection ───",
        f"Method:               Regression Residual (|residual| > {OUTLIER_SIGMA}σ)",
        f"Outlier count:        {len(outlier_systems)} / {len(sys_ids)}",
        f"Outlier ratio:        {outlier_ratio:.4f}",
        "",
        "─── Outlier Systems ───",
    ]
    for sys_id in outlier_systems:
        info = outlier_output["per_system"][sys_id]
        report_lines.append(
            f"  {sys_id} ({info['real_name']:30s}): "
            f"FAD={info['fad']:.2f}, MOS={info['mos']:.2f}, "
            f"residual={info['residual']:.4f}"
        )
    report_lines.extend(["", "=" * 60])

    report_text = "\n".join(report_lines)
    with open(OUTPUT_DIR / "correlation_report.txt", "w") as f:
        f.write(report_text)
    print(f"[INFO] Saved correlation_report.txt")
    print(f"\n{report_text}")


if __name__ == "__main__":
    main()
