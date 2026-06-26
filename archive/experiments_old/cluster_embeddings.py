import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler


# load embeddings

X = pd.read_csv(
    "../results/learned_embeddings.csv"
)


# normalize

X_scaled = StandardScaler().fit_transform(X)


# clustering

clusterer = DBSCAN(
    eps=0.8,
    min_samples=10
)


labels = clusterer.fit_predict(
    X_scaled
)


X["cluster"] = labels


print(
    X["cluster"].value_counts()
)


X.to_csv(
    "../results/ssl_clusters.csv",
    index=False
)