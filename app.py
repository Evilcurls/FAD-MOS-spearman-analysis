"""
app.py
======
Flask web server for the FAD × MOS academic interactive visualization system.
"""

import json
import os
from pathlib import Path
from flask import Flask, render_template, jsonify, send_from_directory, request

app = Flask(__name__)

# ─── Data paths ───────────────────────────────────────────────────────────────

OUTPUT_DIR = Path("output")
BVCC_WAV_DIR = Path("data/bvcc/main/DATA/wav")
MOS_LIST_FILES = [
    Path("data/bvcc/main/DATA/sets/train_mos_list.txt"),
    Path("data/bvcc/main/DATA/sets/val_mos_list.txt"),
    Path("data/bvcc/main/DATA/sets/test_mos_list.txt"),
]

# ─── Cache loaded data ────────────────────────────────────────────────────────

_cache = {}


def _load_json(name):
    if name not in _cache:
        fpath = OUTPUT_DIR / name
        if fpath.exists():
            with open(fpath, "r") as f:
                _cache[name] = json.load(f)
        else:
            _cache[name] = {}
    return _cache[name]


def _load_utterance_mos():
    if "utt_mos" not in _cache:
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
        _cache["utt_mos"] = utt_mos
    return _cache["utt_mos"]


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/scatter-data")
def scatter_data():
    """Return merged FAD + MOS + outlier data for the scatter plot."""
    fad_scores = _load_json("fad_scores.json")
    mos_scores = _load_json("mos_scores.json")
    outliers = _load_json("outliers.json")

    per_system = outliers.get("per_system", {})

    data_points = []
    for sys_id, info in per_system.items():
        data_points.append({
            "system_id": sys_id,
            "fad": info["fad"],
            "mos": info["mos"],
            "residual": info["residual"],
            "is_outlier": info["is_outlier"],
            "real_name": info.get("real_name", "unknown"),
            "n_utterances": fad_scores.get(sys_id, {}).get("n_utterances", 0),
        })

    return jsonify({
        "points": data_points,
        "stats": {
            "pearson_r": None,  # computed on frontend from data
            "spearman_r": None,
            "outlier_ratio": outliers.get("outlier_ratio", 0),
            "outlier_count": outliers.get("outlier_count", 0),
            "total_systems": outliers.get("total_systems", 0),
            "regression_slope": outliers.get("regression_slope", 0),
            "regression_intercept": outliers.get("regression_intercept", 0),
        },
    })


@app.route("/api/system/<system_id>")
def system_detail(system_id):
    """Return detailed info for a specific system."""
    mos_scores = _load_json("mos_scores.json")
    fad_scores = _load_json("fad_scores.json")
    outliers = _load_json("outliers.json")
    utt_mos = _load_utterance_mos()

    sys_info = mos_scores.get(system_id, {})
    fad_info = fad_scores.get(system_id, {})
    outlier_info = outliers.get("per_system", {}).get(system_id, {})

    # Get utterances for this system
    utterances = []
    for utt_name, utt_score in sorted(sys_info.get("utterances", {}).items()):
        wav_exists = (BVCC_WAV_DIR / utt_name).exists()
        utterances.append({
            "filename": utt_name,
            "mos": utt_score,
            "has_audio": wav_exists,
        })

    # If no utterances in mos_scores, try to find from wav directory
    if not utterances:
        for wav_file in sorted(BVCC_WAV_DIR.glob(f"{system_id}-*.wav")):
            utt_score = utt_mos.get(wav_file.name, None)
            utterances.append({
                "filename": wav_file.name,
                "mos": utt_score,
                "has_audio": True,
            })

    return jsonify({
        "system_id": system_id,
        "real_name": sys_info.get("real_name", outlier_info.get("real_name", "unknown")),
        "system_mos": sys_info.get("system_mos", outlier_info.get("mos")),
        "fad": fad_info.get("fad", outlier_info.get("fad")),
        "n_utterances": len(utterances),
        "is_outlier": outlier_info.get("is_outlier", False),
        "residual": outlier_info.get("residual", 0),
        "utterances": utterances,
    })


@app.route("/api/correlation-report")
def correlation_report():
    """Return the correlation report text."""
    report_path = OUTPUT_DIR / "correlation_report.txt"
    if report_path.exists():
        with open(report_path, "r") as f:
            return jsonify({"report": f.read()})
    return jsonify({"report": "Report not generated yet."})


@app.route("/audio/<path:filename>")
def serve_audio(filename):
    """Serve BVCC audio files."""
    return send_from_directory(str(BVCC_WAV_DIR.resolve()), filename)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  FAD × MOS Academic Interactive Visualization System")
    print("=" * 60)
    print(f"\n  Open in browser: http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
