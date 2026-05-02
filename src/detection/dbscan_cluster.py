import numpy as np
from sklearn.cluster import DBSCAN

def dbscan_cluster(
    points: np.ndarray,
    eps: float = 0.5,
    min_samples: int = 10,
) -> tuple[np.ndarray, int]:
    """
    Cluster a point cloud using DBSCAN.

    Args:
        points:      (N, 3)  point cloud [x, y, z].
        eps:         Maximum distance between two samples in the same cluster.
        min_samples: Minimum number of points to form a dense region (core point).

    Returns:
        labels:     (N,)  cluster label for each point.
                    -1 means noise (not assigned to any cluster).
        n_clusters: Total number of clusters found (excluding noise).
    """

    if len(points) == 0:
        return np.array([]), 0
        
    # only use XYZ for clustering, ignore other features if present
    xyz = points[:, :3]
    
    # initialize DBSCAN and fit to the data
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(xyz)
    labels = clustering.labels_
    
    # count the number of clusters (excluding noise points with label -1)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    return labels, n_clusters
    # raise NotImplementedError("TODO: implement dbscan_cluster()")
