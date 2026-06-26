import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("../results/ssl_embeddings_full.csv")

# features (embedding only)
X = df.drop(columns=["scenario"])

X = StandardScaler().fit_transform(X)

labels = DBSCAN(eps=0.8, min_samples=10).fit_predict(X)

df["cluster"] = labels


print("\nCROSS TAB (FINAL RESULT)")
print(pd.crosstab(df["scenario"], df["cluster"]))