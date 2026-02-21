from src.preprocess import load_data
from models.kmeans_model import run_kmeans
from models.dbscan_model import run_dbscan
from models.hierarchical_model import run_hierarchical

def main():
    df, X, _ = load_data()

    print("----- CLUSTERING RESULTS -----\n")

    # ===============================
    # KMEANS CLUSTERING
    # ===============================
    _, k_df = run_kmeans(X, df.copy())
    print("KMeans Clustering")
    print("Number of clusters:", k_df["cluster"].nunique())
    print()

    # ===============================
    # DBSCAN CLUSTERING
    # ===============================
    _, d_df = run_dbscan(X, df.copy())
    print("DBSCAN Clustering")
    print("Number of clusters (excluding noise):",
          len(set(d_df["cluster"])) - (1 if -1 in d_df["cluster"].values else 0))
    print("Noise points:", (d_df["cluster"] == -1).sum())
    print()

    # ===============================
    # HIERARCHICAL CLUSTERING
    # ===============================
    h_df = run_hierarchical(X, df.copy())
    print("Hierarchical Clustering")
    print("Number of clusters:", h_df["cluster"].nunique())
    print()

    print("----- CLUSTERING COMPLETE -----")

if __name__ == "__main__":
    main()
