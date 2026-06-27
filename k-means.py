import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

X,y,z = make_blobs(n_samples = 500,n_features = 2, centers = 7, random_state = 23, return_centers=True)

k = 7
clusters = {}
np.random.seed(23)

for idx in range(k):
    center = np.random.rand(2)
    points = []
    cluster = {
        'center' : center,
        'points' : []
    }
    
    clusters[idx] = cluster

def distance(p1,p2):
    return np.sqrt(np.sum((p1-p2)**2))

def assign_clusters(X, clusters):
    for idx in range(X.shape[0]):
        dist = []
        
        curr_x = X[idx]
        
        for i in range(k):
            dis = distance(curr_x,clusters[i]['center'])
            dist.append(dis)
        curr_cluster = np.argmin(dist)
        clusters[curr_cluster]['points'].append(curr_x)
    return clusters

def update_clusters(X, clusters):
    for i in range(k):
        points = np.array(clusters[i]['points'])
        if points.shape[0] > 0:
            new_center = points.mean(axis =0)
            clusters[i]['center'] = new_center
            
            clusters[i]['points'] = []
    return clusters

def pred_cluster(X, clusters):
    pred = []
    for i in range(X.shape[0]):
        dist = []
        for j in range(k):
            dist.append(distance(X[i],clusters[j]['center']))
        pred.append(np.argmin(dist))
    return pred


for i in range(10):
    pred = pred_cluster(X,clusters)
    clusters = assign_clusters(X,clusters)
    clusters = update_clusters(X,clusters)
plt.scatter(X[:,0],X[:,1],c = y)
for j in clusters:
    center = clusters[j]['center']
    plt.scatter(center[0],center[1],marker = '^',c = 'red')
plt.show()