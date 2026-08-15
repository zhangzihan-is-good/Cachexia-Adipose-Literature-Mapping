import os
import json
import csv
import random
import warnings
from typing import List, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# Use a non-interactive Matplotlib backend in headless environments.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import ListedColormap, BoundaryNorm

# ================= Runtime environment ================= #
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# ================= User-configurable parameters ================= #
DATA_DIR = "./data_json"          # Directory containing the embedding JSON files.
FILE_TEMPLATE = "json{}.json"     # Filename template, e.g., json1.json and json2.json.
SELECTED_FILE_IDS = [1,2,4,5,6,7,8,10,12,13,14,15,18,19,20,21,22,27,28,32,37,38,39,40,47,52,54,55,64,67,72,76,77,79,80,81,83,86,88,89,90,91,93,94,95,97,98,100,101,105,106,108,111,112,113,115,116,117,118,122,123,124,125,126,127,128,130,131,132,133,135,136,137,139,146,148,149,151,153,154,156,160]  # Only cluster files matching these numeric IDs.

TARGET_DIM = 1024                 # Embedding dimension; vectors are truncated or zero-padded as needed.
PCA_DIM = 1024
RESULT_CSV = "tsne_kmeans_results.csv"
PLOT_PNG = "tsne_clusters.png"
RANDOM_STATE = 42
VIEW_METHOD = "trimap"            # Options: pca, umap, isomap, lle, spectral, mds, trimap, pacmap, phate, tsne.

# An appropriate value needs to be determined based on the number of documents
MIN_K = m
MAX_K = n
# ==================================================== #

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def compute_2d_embedding(X_std: np.ndarray, method: str, random_state: int) -> np.ndarray:
    method = method.lower()

    if method == "pca":
        from sklearn.decomposition import PCA
        return PCA(n_components=2, random_state=random_state).fit_transform(X_std)

    if method == "umap":
        import umap
        return umap.UMAP(
            n_components=2,
            n_neighbors=15,
            min_dist=0.1,
            random_state=random_state
        ).fit_transform(X_std)

    if method == "isomap":
        from sklearn.manifold import Isomap
        return Isomap(n_neighbors=10, n_components=2).fit_transform(X_std)

    if method == "lle":
        from sklearn.manifold import LocallyLinearEmbedding
        return LocallyLinearEmbedding(
            n_neighbors=10,
            n_components=2,
            method="standard",
            random_state=random_state
        ).fit_transform(X_std)

    if method == "spectral":
        from sklearn.manifold import SpectralEmbedding
        return SpectralEmbedding(
            n_components=2,
            n_neighbors=10,
            random_state=random_state
        ).fit_transform(X_std)

    if method == "mds":
        from sklearn.manifold import MDS
        return MDS(
            n_components=2,
            n_init=1,
            random_state=random_state
        ).fit_transform(X_std)

    if method == "trimap":
        import trimap  # pip install trimap
        return trimap.TRIMAP(n_dims=2).fit_transform(X_std)

    if method == "pacmap":
        import pacmap  # pip install pacmap
        return pacmap.PaCMAP(
            n_components=2,
            random_state=random_state
        ).fit_transform(X_std)

    if method == "phate":
        import phate  # pip install phate
        return phate.PHATE(n_components=2).fit_transform(X_std)

    if method == "tsne":
        from sklearn.manifold import TSNE
        perplexity = max(5, min(40, X_std.shape[0] // 3, X_std.shape[0] - 1))
        return TSNE(
            n_components=2,
            perplexity=perplexity,
            learning_rate=200.0,
            max_iter=1200,
            init="random",
            random_state=random_state
        ).fit_transform(X_std)

    raise ValueError(f"Unsupported VIEW_METHOD: {method}")


def _fix_dim(vec: List[float], target_dim: int) -> List[float]:
    vec = list(map(float, vec))
    if len(vec) == target_dim:
        return vec
    if len(vec) > target_dim:
        return vec[:target_dim]
    return vec + [0.0] * (target_dim - len(vec))


def build_selected_file_list(data_dir: str, file_template: str, file_ids: List[int]) -> List[str]:
    """Build the input file list from the requested numeric IDs."""
    ids = sorted(set(int(i) for i in file_ids))
    files = []
    missing = []

    for i in ids:
        fp = os.path.join(data_dir, file_template.format(i))
        if os.path.isfile(fp):
            files.append(fp)
        else:
            missing.append(fp)

    if missing:
        warnings.warn("The following files do not exist and will be skipped:\n" + "\n".join(missing))

    if not files:
        raise FileNotFoundError(
            "No files matched the requested IDs. Check DATA_DIR, FILE_TEMPLATE, "
            "and SELECTED_FILE_IDS."
        )

    return files


def load_embeddings_openai_json(file_list: List[str], target_dim: int) -> Tuple[List[str], np.ndarray]:
    """
    Load embeddings from the specified JSON files.

    Expected structure:
    {
        "data": [
            {"embedding": [...], "index": 0},
            {"embedding": [...], "index": 1}
        ]
    }
    """
    files = sorted(file_list)
    if not files:
        raise FileNotFoundError("No readable JSON files were provided.")

    names = []
    vectors = []

    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                obj = json.load(f)

            data = obj.get("data", [])
            if not isinstance(data, list) or not data:
                warnings.warn(f"[Skipped] {fp}: 'data' is missing or empty.")
                continue

            for i, item in enumerate(data):
                emb = item.get("embedding", None)
                if not (isinstance(emb, list) and emb and all(isinstance(x, (int, float)) for x in emb)):
                    warnings.warn(f"[Skipped] {fp}, item {i}: no valid 'embedding'.")
                    continue

                vec = _fix_dim(emb, target_dim)
                idx = item.get("index", i)

                names.append(f"{os.path.basename(fp)}#{idx}")
                vectors.append(vec)

        except Exception as e:
            warnings.warn(f"[Skipped] {fp}: {e}")

    if not vectors:
        raise ValueError("No valid embeddings were loaded from the selected files.")

    return names, np.asarray(vectors, dtype=np.float32)


def choose_k_by_elbow(X: np.ndarray, k_min: int, k_max: int) -> int:
    n = X.shape[0]
    if n <= 2:
        return n

    k_min_eff = max(2, min(k_min, n - 1))
    k_max_eff = max(k_min_eff, min(k_max, n - 1))
    ks = list(range(k_min_eff, k_max_eff + 1))
    if not ks:
        return max(1, min(n, k_min))

    inertias = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        km.fit(X)
        inertias.append(float(km.inertia_))

    if len(ks) == 1:
        return ks[0]

    ks_arr = np.asarray(ks, dtype=np.float64)
    inert_arr = np.asarray(inertias, dtype=np.float64)

    if ks_arr[-1] != ks_arr[0]:
        ks_norm = (ks_arr - ks_arr[0]) / (ks_arr[-1] - ks_arr[0])
    else:
        ks_norm = np.zeros_like(ks_arr)

    inert_min, inert_max = inert_arr.min(), inert_arr.max()
    if inert_max == inert_min:
        return ks[0]

    inert_norm = (inert_arr - inert_min) / (inert_max - inert_min)
    points = np.column_stack((ks_norm, inert_norm))

    start_point = points[0]
    end_point = points[-1]
    line_vec = end_point - start_point
    line_len = np.linalg.norm(line_vec)
    if line_len == 0:
        return ks[0]

    distances = []
    for p in points:
        dist = abs(
            line_vec[0] * (p[1] - start_point[1]) -
            line_vec[1] * (p[0] - start_point[0])
        ) / line_len
        distances.append(dist)

    best_idx = int(np.argmax(distances))
    return ks[best_idx]


def main():
    # 1) Select the JSON files matching the requested IDs.
    selected_files = build_selected_file_list(DATA_DIR, FILE_TEMPLATE, SELECTED_FILE_IDS)
    print("Files selected for clustering:")
    for fp in selected_files:
        print("  ", fp)

    # 2) Load the embedding vectors.
    names, X = load_embeddings_openai_json(selected_files, TARGET_DIM)

    # 3) Standardize the embedding vectors.
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    # 4) Use PCA features for clustering in the high-dimensional space.
    pca_dim_eff = min(PCA_DIM, X_std.shape[1], X_std.shape[0] - 1)
    if pca_dim_eff >= 2:
        X_feat = PCA(n_components=pca_dim_eff, random_state=RANDOM_STATE).fit_transform(X_std)
    else:
        X_feat = X_std

    # 5) Select k and perform K-means clustering.
    k = choose_k_by_elbow(X_feat, MIN_K, MAX_K)
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = kmeans.fit_predict(X_feat)

    # 6) Reduce the embeddings to two dimensions for visualization.
    X_2d = compute_2d_embedding(X_std, method=VIEW_METHOD, random_state=RANDOM_STATE)

    # 7) Save the clustering results as CSV.
    with open(RESULT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "x", "y", "cluster"])
        for name, (x, y), c in zip(names, X_2d, labels):
            writer.writerow([name, float(x), float(y), int(c)])

    # 8) Plot the two-dimensional embedding.
    plt.figure(figsize=(7.5, 6.5), dpi=140)
    ax = plt.gca()

    uniq = np.unique(labels)

    FIXED_COLORS = ["#FFD47D", "#FFA288", "#929EAB", "#84ADDC"]
    cmap = ListedColormap([FIXED_COLORS[i % len(FIXED_COLORS)] for i in range(len(uniq))], name="fixed4")
    boundaries = np.arange(-0.5, len(uniq) + 0.5, 1.0)
    norm = BoundaryNorm(boundaries, cmap.N)

    # Use a different marker shape for each cluster.
    MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '>', '<', 'h']

    for c in uniq:
        pts = X_2d[labels == c]
        base_col = cmap(norm(c))
        marker = MARKERS[int(c) % len(MARKERS)]

        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=26,
            marker=marker,
            c=[base_col],
            alpha=1.0,
            linewidths=0.0,
            zorder=1.0
        )

    plt.title(f"{VIEW_METHOD} + KMeans (k={k})")
    plt.tight_layout()
    plt.savefig(PLOT_PNG)
    plt.close()

    print("\nDone.")
    print(f"   Samples: {len(names)}")
    print(f"   Selected number of clusters (k): {k}")
    print(f"   Results table: {RESULT_CSV}")
    print(f"   Scatter plot: {PLOT_PNG}")


if __name__ == "__main__":
    main()
