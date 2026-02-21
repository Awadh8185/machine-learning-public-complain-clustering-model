from sklearn.cluster import KMeans

def run_kmeans(X, df):
    n_clusters = df["category"].nunique()

    model = KMeans(n_clusters=n_clusters, random_state=42)
    df["cluster"] = model.fit_predict(X)

    return model, df
