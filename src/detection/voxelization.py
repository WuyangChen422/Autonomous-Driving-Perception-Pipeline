import numpy as np


def voxelize(
    points: np.ndarray,
    voxel_size: list[float],
    pc_range: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Partition a point cloud into a 3D voxel grid and return non-empty voxels.

    Algorithm outline:
        1. Clip / filter points to ``pc_range``.
        2. Compute the integer voxel index (ix, iy, iz) for each point.
        3. Group points by their voxel index.
        4. For each non-empty voxel, compute the centre coordinate and the
           mean feature vector (e.g. mean x, y, z, intensity).

    Args:
        points:     (N, C)  point cloud, with at least columns [x, y, z].
                    Typical C = 4 for [x, y, z, intensity].
        voxel_size: [vx, vy, vz]  size of each voxel in metres.
        pc_range:   [x_min, y_min, z_min, x_max, y_max, z_max]
                    The axis-aligned bounding box to consider.

    Returns:
        voxel_centers:   (M, 3)  centre coordinates of each non-empty voxel.
        voxel_features:  (M, C)  mean feature vector inside each voxel.
        voxel_counts:    (M,)    number of points in each voxel.
    """
    # 1. Clip / filter points to pc_range
    mask = (
        (points[:, 0] >= pc_range[0]) & (points[:, 0] <= pc_range[3]) &
        (points[:, 1] >= pc_range[1]) & (points[:, 1] <= pc_range[4]) &
        (points[:, 2] >= pc_range[2]) & (points[:, 2] <= pc_range[5])
    )
    points_clipped = points[mask]
    
    if len(points_clipped) == 0:
        return np.zeros((0, 3)), np.zeros((0, points.shape[1])), np.zeros(0, dtype=int)

    # 2. Compute the integer voxel index
    voxel_size_arr = np.array(voxel_size)
    min_bound = np.array(pc_range[:3])
    
    # Round down to obtain the integer index of the 3D mesh.
    voxel_coords = np.floor((points_clipped[:, :3] - min_bound) / voxel_size_arr).astype(np.int32)
    
    # 3. Group points by their voxel index using np.unique
    unique_coords, inverse_indices, voxel_counts = np.unique(
        voxel_coords, axis=0, return_inverse=True, return_counts=True
    )
    
    # 4. Compute centre coordinates and mean features
    # centre coordinates: integer indices * voxel size + minimum bound + half of voxel size
    voxel_centers = unique_coords * voxel_size_arr + min_bound + (voxel_size_arr / 2.0)
    
    # use np.add.at to accumulate features and compute means
    num_voxels = len(unique_coords)
    num_features = points_clipped.shape[1]
    voxel_features_sum = np.zeros((num_voxels, num_features))
    np.add.at(voxel_features_sum, inverse_indices, points_clipped)
    
    voxel_features = voxel_features_sum / voxel_counts[:, np.newaxis]

    return voxel_centers, voxel_features, voxel_counts
    # raise NotImplementedError("TODO: implement voxelize()")
