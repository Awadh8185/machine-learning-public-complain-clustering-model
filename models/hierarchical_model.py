from sklearn.cluster import AgglomerativeClustering

def run_hierarchical(X, df):
    n_clusters = df["category"].nunique()

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="cosine",
        linkage="average"
    )

    df["cluster"] = model.fit_predict(X)
    return df
