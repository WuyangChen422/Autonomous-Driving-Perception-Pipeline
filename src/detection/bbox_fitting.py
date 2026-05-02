import numpy as np
from pyquaternion import Quaternion


def fit_bounding_box(cluster_points: np.ndarray) -> dict:
    """
    Fit a 3D oriented bounding box to a cluster of points.

    The result should be expressed in the **global** frame and follow
    the nuScenes convention:

        - translation: centre of the box  [x, y, z]
        - size:        [width, length, height]   (w along x, l along y, h along z
                       in the box-local frame)
        - rotation:    unit quaternion  [qw, qx, qy, qz]

    Args:
        cluster_points: (N, 3)  points belonging to one cluster.

    Returns:
        dict with keys:
            'translation':  [cx, cy, cz]
            'size':         [w, l, h]
            'rotation':     [qw, qx, qy, qz]
    """
    xyz = cluster_points[:, :3]
    
    # calculate the center of the cluster
    center = np.mean(xyz, axis=0)
    
    # use PCA to find the main orientation of the cluster
    xy = xyz[:, :2] - center[:2]
    cov = np.cov(xy.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    
    # max eigenvalue corresponds to the main direction (length), the other is width
    idx = eigenvalues.argsort()[::-1]
    eigenvectors = eigenvectors[:, idx]
    main_vector = eigenvectors[:, 0]
    
    # calculate yaw angle from the main vector, adjusting for nuScenes convention
    yaw = np.arctan2(main_vector[1], main_vector[0]) - np.pi/2
    q = Quaternion(axis=[0, 0, 1], angle=yaw)
    
    # calculate Size [w, l, h]
    # convert points to the local box frame defined by the eigenvectors
    local_xy = np.dot(xy, eigenvectors)
    
    # l is along the main direction, w is perpendicular, h is the z range
    l = np.max(local_xy[:, 0]) - np.min(local_xy[:, 0])
    w = np.max(local_xy[:, 1]) - np.min(local_xy[:, 1])
    h = np.max(xyz[:, 2]) - np.min(xyz[:, 2])
    
    # avoid zero or negative dimensions which can cause issues in classification
    w = max(w, 0.1)
    l = max(l, 0.1)
    h = max(h, 0.1)

    return {
        'translation': [float(center[0]), float(center[1]), float(center[2])],
        'size': [float(w), float(l), float(h)],
        'rotation': list(q)
    }
    """
    if True:
        raise NotImplementedError("TODO: implement fit_bounding_box()")
    
    return {'translation': [None, None, None], 'size': [None, None, None], 'rotation': [None, None, None, None]}
    """


def classify_cluster(size: list[float], num_points: int = 0) -> tuple[str, float]:
    """
    Classify a cluster as a nuScenes detection class using geometric
    heuristics (box dimensions and optionally point count).

    Rough guidelines (metres):
        car:                 3.5 < length < 6.0,   1.5 < width < 2.5
        truck:               6.0 < length < 12.0
        bus:                 length > 10
        pedestrian:          length < 1.0,  height 1.2 – 2.0
        bicycle/motorcycle:  1.2 < length < 2.5,   height < 1.8
        traffic_cone:        very small,  height < 1.0
        barrier:             long & thin,  height < 1.2

    Args:
        size:        [width, length, height] of the fitted box.
        num_points:  Number of points in the cluster (optional heuristic).

    Returns:
        (detection_name, detection_score)
        detection_name:  one of the 10 nuScenes detection classes.
        detection_score: a confidence estimate in [0, 1].
    """
    w, l, h = size
    score = 0.8  # default confidence score
    
    if 3.5 < l < 6.0 and 1.5 < w < 2.5:
        return "car", score
    elif 6.0 <= l < 12.0:
        return "truck", score
    elif l >= 12.0:
        return "bus", score
    elif l < 1.0 and 1.2 < h < 2.0:
        return "pedestrian", score
    elif 1.2 <= l <= 2.5 and h < 1.8:
        return "bicycle", score 
    elif l < 1.0 and w < 1.0 and h < 1.0:
        return "traffic_cone", score
    elif l > 1.0 and w < 1.0 and h < 1.2:
        return "barrier", score
    else:
        # none of the above classes matched, return a default class with low confidence
        return "car", 0.3
    #  raise NotImplementedError("TODO: implement classify_cluster()")
    # return "NONE", None
