import pandas as pd


# Load SSL results

ssl = pd.read_csv("../results/ssl_clusters.csv")

print("SSL Crosstab:")
print(pd.crosstab(ssl["scenario"], ssl["cluster"]))