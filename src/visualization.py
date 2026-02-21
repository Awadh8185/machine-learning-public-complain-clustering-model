from src.preprocess import load_data
from models.kmeans_model import run_kmeans
from models.dbscan_model import run_dbscan
from models.hierarchical_model import run_hierarchical

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

def plot_scatter(X_2d, labels, title):
    plt.figure(figsize=(6, 5))
    plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, s=12)
    plt.title(title)
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.tight_layout()
    plt.show()

def main():
    # Load data & embeddings
    df, X, _ = load_data()

    # Reduce to 2D for visualization
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X)

    # ===============================
    # KMEANS VISUALIZATION
    # ===============================
    _, k_df = run_kmeans(X, df.copy())
    plot_scatter(X_2d, k_df["cluster"].values, "KMeans Clustering (PCA)")

    # ===============================
    # DBSCAN VISUALIZATION
    # ===============================
    _, d_df = run_dbscan(X, df.copy())
    plot_scatter(X_2d, d_df["cluster"].values, "DBSCAN Clustering (PCA)")

    # ===============================
    # HIERARCHICAL VISUALIZATION
    # ===============================
    h_df = run_hierarchical(X, df.copy())
    plot_scatter(X_2d, h_df["cluster"].values, "Hierarchical Clustering (PCA)")

if __name__ == "__main__":
    main()
