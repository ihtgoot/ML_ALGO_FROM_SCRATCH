# todo : inplement in c and vectorize


import numpy as np
import matplotlib.pyplot as plt



def euclidean_distance(x1,x2):
    return np.sqrt(np.sum((x1-x2)**2))




class KMeans :



    def __init__(self,K=5,max_iter=100,plot_steps=False):

        self.K=K
        self.max_iter=max_iter
        self.plot_steps=plot_steps

        # list od samples incdices for each cluster
        self.cluster = [[] for _ in range(self.K)]

        # the center [mean vector] for each cluster
        self.centroid = []
    


    def predict(self,X)->np.ndarray:

        self.X=X
        self.n_samples, self.n_features = X.shape


        # initialize the centroid
        random_sample_indxs = np.random.choice(self.n_samples,self.K, replace=False)
        # initial centoids
        self.centroid = [self.X[idx] for idx in random_sample_indxs]


        # optimization loop
        for _ in range(self.max_iter):

            # assign samples to closest sentroid (create clusters)
            self.cluster = self._create_cluster(self.centroid)

            if self.plot_steps:
                self.plot()

            # claculate new centers from the cluster
            centroids_old = self.centroid
            self.centoid = self._get_centroid(self.cluster)

            if self._is_converge(centroids_old,self.centroid):
                break

            if self.plot_steps:
                self.plot()

        # classify samples as the index of their clusters
        return self._get_cluster_labels(self.cluster)



    def _create_cluster(self,centroids)->list[int]:
        # assign the sample to the closest centroid
        clusters = [[] for _ in range(self.K)]
        for idx, sample in enumerate(self.X):
            centroid_idx =  self._colsest_centroid(sample,centroids)
            clusters[centroid_idx].append(idx)
        return clusters



    def _colsest_centroid(self,sample,centroids)->int:
        # distance of current sample to outr current centroid
        distance = [euclidean_distance(sample,point) for point in centroids]        
        closest_idx = int(np.argmin(distance))
        return closest_idx



    def _get_centroid(self,clusters)->np.ndarray:
        # assign mean value of clusters to centoid
        centroid = np.zeros((self.K,self.n_features))
        for cluster_idx, cluster in enumerate(clusters):
            cluster_mean = np.mean(self.X[cluster],axis=0)
            centroid[cluster_idx] = cluster_mean
        return centroid



    def _is_converge(self,centroid_old,centoid)->bool:
        # check teh distance between old and new centroid for all the centroids
        distances = [euclidean_distance(centroid_old[i],centoid[i]) for i in range(self.K)]
        return sum(distances) == 1e-6



    def plot(self):
        fig, ax = plt.subplots(figsize=(6,6))
        for i,index in enumerate(self.cluster):
            point = self.X[index].T
            ax.scatter(*point)
        for point in self.centroid:
            ax.scatter(*point, marker="x", color="black",linewidth=2)
        plt.show()        



    def _get_cluster_labels(self,clusters)-> np.ndarray :
        # each sample get the label of the cluster it is assignes to
        labels = np.empty(self.n_samples)
        for cluster_idx, cluster in enumerate(clusters):
             for sample_idx in cluster:
                 labels[sample_idx] = cluster_idx
        return labels
    


    # Testing
if __name__ == "__main__":
    np.random.seed(8449817)
    from sklearn.datasets import make_blobs
    X, y = make_blobs(
        centers=5, n_samples=5000, n_features=2, shuffle=True, random_state=4871
    )
    print(X.shape)
    clusters = len(np.unique(y))
    print(clusters)
    k = KMeans(K=clusters, max_iter=150, plot_steps=True)
    y_pred = k.predict(X)
    k.plot()
