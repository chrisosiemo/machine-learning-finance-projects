"""
clustering investors

"""

from pandas import set_option
import pandas as pd
# ---------------------------------------------------------------------------

# ======================================================================
# 1. Problem definition
# ======================================================================

# ======================================================================
# 2. Getting started—loading the data and Python packages
# ======================================================================

# ======================================================================
# 2.1. Loading the Python packages.
# ======================================================================
#Import packages for clustering techniques
from sklearn.cluster import KMeans, AgglomerativeClustering,AffinityPropagation
from sklearn.metrics import adjusted_mutual_info_score
from sklearn import cluster, covariance, manifold

# ======================================================================
# 2.2. Loading the data.
# ======================================================================
# load dataset
dataset = pd.read_excel('ProcessedData.xlsx')

# ======================================================================
# 3. Exploratory data analysis
# ======================================================================

# ======================================================================
# 3.1. Descriptive statistics.
# ======================================================================
dataset.shape
# peek at data
set_option('display.width', 100)
dataset.head(5)

# ======================================================================
# 3.2. Data visualization.
# ======================================================================

# ======================================================================
# 4. Data preparation
# ======================================================================

# ======================================================================
# 4.1. Data cleaning.
# ======================================================================
print('Null Values =', dataset.isnull().values.any())
X=X.drop(['ID'], axis=1)

# ======================================================================
# 4.2. Data transformation.
# ======================================================================

# ======================================================================
# 5. Evaluate algorithms and models
# ======================================================================

# ======================================================================
# 5.1. k-means clustering.
# ======================================================================

# Sum of squared errors (SSE) within clusters

# Silhouette score
nclust=7
#Fit with k-means
k_means = cluster.KMeans(n_clusters=nclust)
k_means.fit(X)
#Extracting labels
target_labels = k_means.predict(X)

# ======================================================================
# 5.2. Affinity propagation.
# ======================================================================
ap = AffinityPropagation()
ap.fit(X)
clust_labels2 = ap.predict(X)
cluster_centers_indices = ap.cluster_centers_indices_
labels = ap.labels_
n_clusters_ = len(cluster_centers_indices)
print('Estimated number of clusters: %d' % n_clusters_)

# ======================================================================
# 5.3. Cluster evaluation.
# ======================================================================
from sklearn import metrics
print("km", metrics.silhouette_score(X, k_means.labels_))
print("ap", metrics.silhouette_score(X, ap.labels_))

# ======================================================================
# 6. Cluster intuition
# ======================================================================
cluster_output= pd.concat([pd.DataFrame(X),  pd.DataFrame(k_means.labels_, \
  columns = ['cluster'])],axis=1)
output=cluster_output.groupby('cluster').mean()

# Demographics Features: Plot for each of the clusters
output[['AGE','EDUC','MARRIED','KIDS','LIFECL','OCCAT']].\
plot.bar(rot=0, figsize=(18,5));

# Financial and Behavioral Attributes: Plot for each of the clusters
output[['HHOUSES','NWCAT','INCCL','WSAVED','SPENDMOR','RISK']].\
plot.bar(rot=0, figsize=(18,5));
