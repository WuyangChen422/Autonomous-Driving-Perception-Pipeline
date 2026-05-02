import numpy as np


def ransac_ground_removal(
    points: np.ndarray,
    distance_threshold: float = 0.3,
    max_iterations: int = 1000,
    n_sample: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Remove ground points by fitting a plane with RANSAC.

    Algorithm outline:
        1. Repeat for ``max_iterations``:
            a. Randomly sample ``n_sample`` points.
            b. Fit a plane through those points  (solve for [a, b, c, d]).
            c. Compute distances of ALL points to the plane.
            d. Count inliers (distance < ``distance_threshold``).
            e. Keep the model with the most inliers.
        2. Separate inliers (ground) from outliers (non-ground).

    Plane equation:  ax + by + cz + d = 0,  with  ||[a,b,c]|| = 1.

    Args:
        points:              (N, 3+)  point cloud (at least x, y, z columns).
        distance_threshold:  Maximum point-to-plane distance for an inlier.
        max_iterations:      Number of RANSAC iterations.
        n_sample:            Points sampled per iteration (>=3 for a plane).

    Returns:
        non_ground_points:  (M, C)  points classified as non-ground.
        ground_points:      (K, C)  points classified as ground.
        plane_model:        (4,)    [a, b, c, d] of the best plane.
    """

    best_inliers_count = 0
    best_mask = None
    best_plane_model = np.array([0.0, 0.0, 1.0, 0.0]) # default plane: z=0
    
    N = len(points)
    if N < n_sample:
        return points, np.zeros((0, points.shape[1])), best_plane_model
        
    xyz = points[:, :3]

    for _ in range(max_iterations):
        # a. randomly sample n_sample points
        idx = np.random.choice(N, n_sample, replace=False)
        sampled_pts = xyz[idx]
        
        # b. fit plane (using cross product of 3 points to get normal vector)
        v1 = sampled_pts[1] - sampled_pts[0]
        v2 = sampled_pts[2] - sampled_pts[0]
        normal = np.cross(v1, v2)
        norm_len = np.linalg.norm(normal)
        
        # avoid degenerate cases where points are collinear (normal vector is zero)
        if norm_len < 1e-6:
            continue
            
        normal = normal / norm_len
        a, b, c = normal
        d = -np.dot(normal, sampled_pts[0])
        
        # c. & d. compute distances and count inliers
        distances = np.abs(np.dot(xyz, normal) + d)
        inlier_mask = distances < distance_threshold
        inliers_count = np.sum(inlier_mask)
        
        # e. update best model if this one is better
        if inliers_count > best_inliers_count:
            best_inliers_count = inliers_count
            best_mask = inlier_mask
            best_plane_model = np.array([a, b, c, d])

    if best_mask is None:
        return points, np.zeros((0, points.shape[1])), best_plane_model
        
    ground_points = points[best_mask]
    non_ground_points = points[~best_mask]

    return non_ground_points, ground_points, best_plane_model
    # raise NotImplementedError("TODO: implement ransac_ground_removal()")
