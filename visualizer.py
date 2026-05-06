"""降维与可视化模块"""

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from umap import UMAP


def run_tsne(vectors: np.ndarray, perplexity: int = 30, learning_rate: float = 200.0, random_state: int = 42) -> np.ndarray:
    """
    运行t-SNE降维

    返回: (n, 2) 的2D坐标
    """
    n = vectors.shape[0]
    # perplexity必须小于样本数
    actual_perplexity = min(perplexity, n - 1)

    tsne = TSNE(
        n_components=2,
        perplexity=actual_perplexity,
        learning_rate=learning_rate,
        max_iter=1000,
        random_state=random_state,
        metric="cosine",
    )
    coords = tsne.fit_transform(vectors)
    return coords


def run_umap(vectors: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1, random_state: int = 42) -> np.ndarray:
    """
    运行UMAP降维

    返回: (n, 2) 的2D坐标
    """
    n = vectors.shape[0]
    actual_neighbors = min(n_neighbors, n - 1)

    reducer = UMAP(
        n_components=2,
        n_neighbors=actual_neighbors,
        min_dist=min_dist,
        metric="cosine",
        random_state=random_state,
    )
    coords = reducer.fit_transform(vectors)
    return coords


def build_plot_df(coords: np.ndarray, meta_df: pd.DataFrame) -> pd.DataFrame:
    """将降维坐标与元数据合并为绘图用DataFrame"""
    plot_df = meta_df.copy()
    plot_df["x"] = coords[:, 0]
    plot_df["y"] = coords[:, 1]
    return plot_df
