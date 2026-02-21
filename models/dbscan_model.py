from sklearn.cluster import DBSCAN

def run_dbscan(X, df):
    model = DBSCAN(eps=0.5, min_samples=5, metric="cosine")
    df["cluster"] = model.fit_predict(X)

    return model, df
