import numpy as np
from scipy.optimize import linear_sum_assignment

from src.tracking.kalman_filter import KalmanFilter3D
from src.utils import make_tracking_entry


class Track:
    """Internal bookkeeping for a single tracked object."""

    _next_id = 0

    def __init__(self, detection: dict, dt: float = 0.5):
        """
        Args:
            detection: One detection dict from the detector
                       (with keys 'translation', 'size', 'rotation',
                        'detection_name', 'detection_score').
            dt: Time step (seconds) between keyframes.
        """
        self.track_id = f"track_{Track._next_id:04d}"
        Track._next_id += 1

        self.detection_name = detection.get("detection_name", "car")
        self.size = list(detection["size"])
        self.rotation = list(detection["rotation"])
        self.score = float(detection.get("detection_score", 0.5))

        pos = np.array(detection["translation"][:3], dtype=float)
        self.kf = KalmanFilter3D(initial_position=pos, dt=dt)

        self.hits = 1           # consecutive frames matched
        self.age = 0            # frames since creation
        self.time_since_update = 0

    def predict(self):
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1

    def update(self, detection: dict):
        pos = np.array(detection["translation"][:3], dtype=float)
        self.kf.update(pos)
        self.hits += 1
        self.time_since_update = 0
        # optionally refresh size / rotation / name / score
        self.size = list(detection["size"])
        self.rotation = list(detection["rotation"])
        self.detection_name = detection.get("detection_name", self.detection_name)
        self.score = float(detection.get("detection_score", self.score))


class MultiObjectTracker:
    """
    Multi-Object Tracker using Kalman Filter + Hungarian algorithm.

    Usage:
        tracker = MultiObjectTracker()
        for frame_detections in all_frames:
            tracked_objects = tracker.update(frame_detections, sample_token)
    """

    def __init__(
        self,
        max_age: int = 3,
        min_hits: int = 1,
        association_threshold: float = 4.0,
        dt: float = 0.5,
    ):
        """
        Args:
            max_age:               Delete a track after this many
                                   consecutive frames without a match.
            min_hits:              A track must be matched this many
                                   times before appearing in output.
            association_threshold: Max centre distance (m) for matching.
            dt:                    Time between keyframes (s).
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.assoc_threshold = association_threshold
        self.dt = dt
        self.tracks: list[Track] = []

    def reset(self):
        """Clear all tracks (call between scenes)."""
        self.tracks = []
        Track._next_id = 0

    def update(self, detections: list[dict], sample_token: str) -> list[dict]:
        """
        Process one frame of detections and return tracking entries.

        Steps:
            1. Predict all existing tracks forward.
            2. Build cost matrix (centre distance).
            3. Solve assignment with Hungarian algorithm.
            4. Update matched tracks, create new tracks for unmatched
               detections, age unmatched tracks.
            5. Prune dead tracks.
            6. Return nuScenes tracking entries for confirmed tracks.

        Args:
            detections:   List of detection dicts for this frame.
            sample_token: The nuScenes sample token.

        Returns:
            List of tracking entry dicts (nuScenes format) for this frame.
        """
        # 1. Predict all existing tracks forward
        for track in self.tracks:
            track.predict()

        num_tracks = len(self.tracks)
        num_dets = len(detections)

        # Extract coordinates to calculate distance
        track_coords = [t.kf.position for t in self.tracks]
        det_coords = [np.array(d["translation"][:3]) for d in detections]

        # 2. Build cost matrix (center distance)
        cost_matrix = np.zeros((num_tracks, num_dets))
        for i in range(num_tracks):
            for j in range(num_dets):
                cost_matrix[i, j] = np.linalg.norm(track_coords[i] - det_coords[j])

        # 3. Solve assignment with Hungarian algorithm
        if num_tracks == 0 or num_dets == 0:
            row_ind, col_ind = np.array([]), np.array([])
        else:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

        unmatched_dets = set(range(num_dets))
        
        # 4. Update matched tracks, create new, age unmatched
        for r, c in zip(row_ind, col_ind):
            # Only matches where the distance is less than the association_threshold are valid.
            if cost_matrix[r, c] <= self.assoc_threshold:
                self.tracks[r].update(detections[c])
                unmatched_dets.remove(c)
        
        # build new tracks for unmatched detections
        for c in unmatched_dets:
            new_track = Track(detections[c], dt=self.dt)
            self.tracks.append(new_track)

        # 5. Prune dead tracks (time_since_update > max_age)
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # 6. Return nuScenes tracking entries for confirmed tracks
        results = []
        for t in self.tracks:
            # Only output tracks that have been updated in the current frame (time_since_update == 0)
            # and have met the minimum hit requirement (hits >= min_hits)
            if t.time_since_update == 0 and t.hits >= self.min_hits:
                
                # nuScenes velocity only needs 2D [vx, vy]
                vel_2d = t.kf.velocity[:2].tolist() 
                
                entry = make_tracking_entry(
                    sample_token=sample_token,
                    translation=t.kf.position.tolist(),
                    size=t.size,
                    rotation=t.rotation,
                    velocity=vel_2d,
                    tracking_id=t.track_id,
                    tracking_name=t.detection_name,
                    tracking_score=t.score
                )
                results.append(entry)

        return results
        # raise NotImplementedError(
        #     "TODO: implement MultiObjectTracker.update()")
