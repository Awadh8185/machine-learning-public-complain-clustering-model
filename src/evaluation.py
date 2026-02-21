from src.preprocess import load_data
from models.kmeans_model import run_kmeans
from models.dbscan_model import run_dbscan
from models.hierarchical_model import run_hierarchical
from sklearn.metrics import silhouette_score

df, X, _ = load_data()

# ===============================
# KMEANS
# ===============================
_, k_df = run_kmeans(X, df.copy())
print("KMeans Silhouette Score:",
      round(silhouette_score(X, k_df["cluster"]), 3))

# ===============================
# DBSCAN
# ===============================
_, d_df = run_dbscan(X, df.copy())
labels = d_df["cluster"].values
mask = labels != -1

if len(set(labels[mask])) > 1:
    print("DBSCAN Silhouette Score:",
          round(silhouette_score(X[mask], labels[mask]), 3))
else:
    print("DBSCAN Silhouette Score: Not enough clusters")

# ===============================
# HIERARCHICAL
# ===============================
h_df = run_hierarchical(X, df.copy())
print("Hierarchical Silhouette Score:",
      round(silhouette_score(X, h_df["cluster"]), 3))
