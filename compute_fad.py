"""
compute_fad.py
==============
Compute Fréchet Audio Distance (FAD) for each BVCC system against VCTK reference.

FAD(system) = ||μ_sys - μ_ref||² + Tr(Σ_sys + Σ_ref - 2(Σ_sys · Σ_ref)^{1/2})
"""

import json
import numpy as np
from pathlib import Path
from scipy.linalg import sqrtm

OUTPUT_DIR = Path("output")
EMBEDDINGS_DIR = OUTPUT_DIR / "embeddings"


def load_embeddings(npz_path):
    """Load embeddings from npz file. Returns (names, vectors)."""
    data = np.load(str(npz_path), allow_pickle=True)
    return list(data["names"]), data["vectors"]


def compute_statistics(embeddings):
    """Compute mean and covariance of embeddings."""
    mu = np.mean(embeddings, axis=0)
    sigma = np.cov(embeddings, rowvar=False)
    return mu, sigma


def frechet_distance(mu1, sigma1, mu2, sigma2):
    """Compute Fréchet Distance between two multivariate Gaussians."""
    diff = mu1 - mu2
    # Product of covariances
    covmean, _ = sqrtm(sigma1 @ sigma2, disp=False)
    # Numerical stability: remove imaginary parts
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fad = np.sum(diff ** 2) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(fad)


def group_by_system(names, vectors):
    """Group embeddings by system_id (extracted from filename prefix)."""
    systems = {}
    for name, vec in zip(names, vectors):
        # Filename format: sys{hash}-utt{hash}.wav
        sys_id = name.split("-")[0]
        if sys_id not in systems:
            systems[sys_id] = []
        systems[sys_id].append(vec)
    return {k: np.array(v) for k, v in systems.items()}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load embeddings
    print("[INFO] Loading BVCC embeddings...")
    bvcc_names, bvcc_vectors = load_embeddings(EMBEDDINGS_DIR / "bvcc_embeddings.npz")
    print(f"[INFO] Loaded {len(bvcc_names)} BVCC embeddings")

    print("[INFO] Loading VCTK embeddings...")
    vctk_names, vctk_vectors = load_embeddings(EMBEDDINGS_DIR / "vctk_embeddings.npz")
    print(f"[INFO] Loaded {len(vctk_names)} VCTK embeddings")

    # Compute VCTK reference statistics (single global distribution)
    print("[INFO] Computing VCTK reference statistics...")
    mu_ref, sigma_ref = compute_statistics(vctk_vectors)

    # Group BVCC by system
    print("[INFO] Grouping BVCC embeddings by system...")
    system_embeddings = group_by_system(bvcc_names, bvcc_vectors)
    print(f"[INFO] Found {len(system_embeddings)} BVCC systems")

    # Compute FAD for each system
    print("[INFO] Computing FAD per system...")
    fad_scores = {}
    skipped = []
    for sys_id, sys_vecs in sorted(system_embeddings.items()):
        n = sys_vecs.shape[0]
        if n < 3:
            # Need at least 3 samples for meaningful covariance
            print(f"[WARN] Skipping {sys_id}: only {n} samples (need >= 3)")
            skipped.append(sys_id)
            continue
        mu_sys, sigma_sys = compute_statistics(sys_vecs)
        fad = frechet_distance(mu_sys, sigma_sys, mu_ref, sigma_ref)
        fad_scores[sys_id] = {
            "fad": fad,
            "n_utterances": n,
        }

    # Save results
    output_path = OUTPUT_DIR / "fad_scores.json"
    with open(output_path, "w") as f:
        json.dump(fad_scores, f, indent=2)

    print(f"\n[DONE] FAD scores saved to {output_path}")
    print(f"  Systems computed: {len(fad_scores)}")
    print(f"  Systems skipped: {len(skipped)} ({skipped})")

    # Quick summary
    fad_values = [v["fad"] for v in fad_scores.values()]
    print(f"\n[SUMMARY]")
    print(f"  FAD range: {min(fad_values):.2f} - {max(fad_values):.2f}")
    print(f"  FAD mean:  {np.mean(fad_values):.2f}")
    print(f"  FAD std:   {np.std(fad_values):.2f}")


if __name__ == "__main__":
    main()
