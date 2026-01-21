# -*- coding: utf-8 -*-
"""
Created on Sun Sep  7 21:45:23 2025

@author: Morteza
"""

# hsi_segment_spyder.py
# Shows plots INLINE in Spyder's Plots pane. No files are saved.

# --- Force Spyder inline backend BEFORE importing pyplot ---
try:
    from IPython import get_ipython
    ip = get_ipython()
    if ip is not None:
        import matplotlib
        matplotlib.use('module://matplotlib_inline.backend_inline', force=True)
        ip.run_line_magic('matplotlib', 'inline')
        try:
            from matplotlib_inline.backend_inline import set_matplotlib_formats
            set_matplotlib_formats('retina')
        except Exception:
            pass
except Exception:
    pass

import os
import numpy as np
import matplotlib.pyplot as plt
from spectral import open_image
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans

# ← set your HDR path here (yours below)
HDR_PATH = r"C:\Users\Morteza\OneDrive\Desktop\PhD\New_Data\8cal_Seurat_AFTER.hdr"

def safe_minmax(x, eps=1e-6):
    x = x.astype(np.float32, copy=False)
    lo = x.min(axis=(0,1), keepdims=True); hi = x.max(axis=(0,1), keepdims=True)
    return (x - lo) / np.maximum(hi - lo, eps)

def apply_bbl(data, md):
    bbl = md.get('bbl')
    if bbl is None:
        return data, np.ones(data.shape[2], bool)
    try:
        keep = np.array(bbl, dtype=int).astype(bool)
        if keep.size != data.shape[2] or keep.sum() == 0:
            return data, np.ones(data.shape[2], bool)
        return data[:, :, keep], keep
    except Exception:
        return data, np.ones(data.shape[2], bool)

def get_wavelengths(md, keep_mask):
    wl = md.get('wavelength')
    if wl is None:
        return np.arange(int(np.sum(keep_mask)), dtype=np.float32)
    try:
        wl = np.array([float(w) for w in wl], dtype=np.float32)
    except Exception:
        wl = np.arange(len(wl), dtype=np.float32)
    if keep_mask is not None and keep_mask.size == wl.size:
        wl = wl[keep_mask]
    return wl

def make_features(cube, n_pca=10, subsample_max=200_000, l2=True, seed=0):
    H, W, B = cube.shape
    X = cube.reshape(-1, B).astype(np.float32)
    bad = ~np.isfinite(X)
    if bad.any(): X[bad] = 0.0
    if l2:
        X = normalize(X, norm='l2', copy=False)
    N = X.shape[0]
    rng = np.random.default_rng(seed)
    X_fit = X if N <= subsample_max else X[rng.choice(N, subsample_max, replace=False)]
    pca = PCA(n_components=n_pca, random_state=seed)
    pca.fit(X_fit)
    Z = pca.transform(X).reshape(H, W, n_pca)
    return Z, pca

def segment_kmeans(Z, k=6, seed=0):
    H, W, C = Z.shape
    Z2 = Z.reshape(-1, C)
    km = MiniBatchKMeans(n_clusters=k, n_init=10, batch_size=10000, random_state=seed)
    km.fit(Z2)
    return km.predict(Z2).reshape(H, W)
u
def compute_cluster_mean_spectra(cube, labels, l2=True):
    H, W, B = cube.shape
    X = cube.reshape(-1, B).astype(np.float32)
    bad = ~np.isfinite(X)
    if bad.any(): X[bad] = 0.0
    if l2: X = normalize(X, norm='l2', copy=False)
    y = labels.reshape(-1)
    k = int(y.max()) + 1
    means = np.zeros((k, B), np.float32)
    for c in range(k):
        sel = (y == c)
        means[c] = X[sel].mean(axis=0) if np.any(sel) else 0
    return means

def show_inline_plots(labels, Z, cube, wavelengths, pca_model):
    # 1) Segmentation
    plt.figure(figsize=(6,6))
    plt.title("Segmentation (K-Means labels)")
    plt.imshow(labels, cmap='tab20'); plt.axis('off'); plt.tight_layout()

    # 2) PCA 1..3 preview
    H, W, C = Z.shape
    img3 = Z if C >= 3 else (np.repeat(Z, 3, axis=2) if C == 1 else np.concatenate([Z, Z[:,:,:1]], axis=2))
    plt.figure(figsize=(6,6))
    plt.title("PCA preview (components 1–3, scaled)")
    plt.imshow(safe_minmax(img3[:, :, :3])); plt.axis('off'); plt.tight_layout()

    # 3) Cluster mean spectra
    means = compute_cluster_mean_spectra(cube, labels, l2=True)
    plt.figure(figsize=(8,5))
    for i in range(means.shape[0]): plt.plot(wavelengths, means[i], label=f"class {i}")
    plt.xlabel("Wavelength (nm)" if wavelengths.ndim == 1 else "Band")
    plt.ylabel("Mean normalized response"); plt.title("Cluster-mean spectra")
    plt.grid(True, alpha=0.3); plt.legend(ncol=2, fontsize=8); plt.tight_layout()

    # 4) PCA explained variance
    evr = pca_model.explained_variance_ratio_
    plt.figure(figsize=(8,4))
    plt.bar(np.arange(1, len(evr)+1), evr)
    plt.xlabel("PCA component"); plt.ylabel("Explained variance ratio")
    plt.title(f"PCA explained variance (sum={evr.sum():.3f})"); plt.tight_layout()

    plt.show()  # pushes all figures to Spyder's Plots pane

def run_segmentation_spyder(hdr_path, k=6, n_pca=10, seed=0):
    if not os.path.isfile(hdr_path):
        raise FileNotFoundError(hdr_path)
    print(f"[+] Opening ENVI image: {hdr_path}")
    img = open_image(hdr_path)
    md = getattr(img, 'metadata', {})
    cube = img.load().astype(np.float32)

    cube, keep = apply_bbl(cube, md)
    wl = get_wavelengths(md, keep)
    print(f"[i] Shape after bbl filtering: {cube.shape} (H, W, B)")

    print(f"[+] Building features (L2 normalize -> PCA({n_pca})) ...")
    Z, pca_model = make_features(cube, n_pca=n_pca, l2=True, seed=seed)

    print(f"[+] Clustering with MiniBatchKMeans(k={k}) ...")
    labels = segment_kmeans(Z, k=k, seed=seed)

    show_inline_plots(labels, Z, cube, wl, pca_model)
    print("[✓] Done.")

# --------- AUTO-RUN IN SPYDER ----------
if __name__ == "__main__":
    run_segmentation_spyder(HDR_PATH, k=6, n_pca=10, seed=0)
