import os
import numpy as np
from tqdm import tqdm
from pyquaternion import Quaternion

# get_lidar_points_in_global -> get_lidar_points_in_ego
from src.utils import (
    get_lidar_points_in_ego,
    get_ego_pose,
    make_detection_entry,
    save_detection_results,
    DETECTION_NAMES,
)
from src.detection.voxelization import voxelize
from src.detection.ransac import ransac_ground_removal
from src.detection.dbscan_cluster import dbscan_cluster
from src.detection.bbox_fitting import fit_bounding_box, classify_cluster


class LidarDetector:
    """Rule-based 3D object detector for LiDAR point clouds."""

    DEFAULT_CONFIG = {
        "voxel_size": [0.2, 0.2, 0.2],
        "pc_range": [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0],
        "ransac_distance_threshold": 0.3,
        "ransac_max_iterations": 1000,
        "dbscan_eps": 0.6,
        "dbscan_min_samples": 10,
        "min_cluster_points": 5,
        "max_cluster_points": 50000,
        "min_box_volume": 0.1,       # m³
        "max_box_volume": 1000.0,    # m³
    }

    def __init__(self, nusc, config: dict | None = None):
        self.nusc = nusc
        self.cfg = {**self.DEFAULT_CONFIG, **(config or {})}

    def _ego_box_to_global(
        self,
        sample_token: str,
        translation_ego: list[float] | np.ndarray,
        rotation_ego: list[float] | np.ndarray,
    ) -> tuple[list[float], list[float]]:
        """
        Convert a box expressed in the ego frame to the nuScenes global frame.
        """
        ego_translation, ego_rotation = get_ego_pose(self.nusc, sample_token)

        center_ego = np.asarray(translation_ego, dtype=float)
        center_global = ego_rotation.rotate(center_ego) + ego_translation

        box_rotation_ego = Quaternion(rotation_ego)
        box_rotation_global = ego_rotation * box_rotation_ego

        rotation_global = [
            float(box_rotation_global.w),
            float(box_rotation_global.x),
            float(box_rotation_global.y),
            float(box_rotation_global.z),
        ]
        return center_global.tolist(), rotation_global

    def detect_single_sample(self, sample_token: str) -> list[dict]:
        # 1. Load Point Cloud Under Ego Frame
        points = get_lidar_points_in_ego(self.nusc, sample_token)
        
        # 2. Voxelization Sampling
        voxel_centers, _, _ = voxelize(
            points, 
            self.cfg["voxel_size"], 
            self.cfg["pc_range"]
        )
        
        # 3. RANSAC ground removal
        non_ground, ground, plane = ransac_ground_removal(
            voxel_centers,
            distance_threshold=self.cfg["ransac_distance_threshold"],
            max_iterations=self.cfg["ransac_max_iterations"]
        )
        
        # 4. DBSCAN clustering
        labels, n_clusters = dbscan_cluster(
            non_ground,
            eps=self.cfg["dbscan_eps"],
            min_samples=self.cfg["dbscan_min_samples"]
        )
        
        detections = []
        
        # 5. Bounding box & Classification
        for i in range(n_clusters):
            cluster_points = non_ground[labels == i]
            
            if len(cluster_points) < self.cfg["min_cluster_points"] or len(cluster_points) > self.cfg["max_cluster_points"]:
                continue
                
            bbox = fit_bounding_box(cluster_points)
            
            vol = bbox["size"][0] * bbox["size"][1] * bbox["size"][2]
            if vol < self.cfg["min_box_volume"] or vol > self.cfg["max_box_volume"]:
                continue
                
            det_name, score = classify_cluster(bbox["size"], len(cluster_points))
            
            # 6. local Ego -> Global 
            global_translation, global_rotation = self._ego_box_to_global(
                sample_token,
                bbox["translation"],
                bbox["rotation"]
            )
            
            # 7. Build detection entry
            det_entry = make_detection_entry(
                sample_token=sample_token,
                translation=global_translation,
                size=bbox["size"],
                rotation=global_rotation,
                detection_name=det_name,
                detection_score=score
            )
            detections.append(det_entry)

        return detections

    def detect_all(self, sample_tokens: list[str], output_path: str):
        results: dict[str, list] = {}
        for token in tqdm(sample_tokens, desc="Detecting"):
            try:
                dets = self.detect_single_sample(token)
                results[token] = dets
            except Exception as e:
                print(f"  Warning: detection failed for {token}: {e}")
                results[token] = []

        save_detection_results(results, output_path)