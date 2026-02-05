# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""ReID-enhanced tracker for multi-object tracking with appearance features."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ultralytics.trackers.bot_sort import BOTrack, BYTETracker
from ultralytics.utils import LOGGER


class ReIDTracker(BYTETracker):
    """
    ReID-enhanced tracker that uses appearance features from detection model.

    This tracker extends BYTETracker with ReID (Re-Identification) features for improved
    association, especially for occluded or distant objects. It combines motion (Kalman filter)
    and appearance (ReID features) for robust tracking.

    Attributes:
        reid_weight (float): Weight for ReID feature matching (0-1, higher = more appearance-based).
        reid_thresh (float): Threshold for ReID feature similarity.
        track_buffer (int): Number of frames to keep lost tracks.
        proximity_thresh (float): IoU threshold for spatial proximity.
        appearance_thresh (float): Cosine similarity threshold for appearance matching.

    Examples:
        >>> tracker = ReIDTracker(args=args, frame_rate=30)
        >>> tracks = tracker.update(detections, img, reid_features)
    """

    def __init__(self, args, frame_rate=30):
        """Initialize ReID tracker with configuration.

        Args:
            args: Tracker configuration with reid_weight, appearance_thresh, etc.
            frame_rate (int): Frame rate of the video.
        """
        super().__init__(args, frame_rate)

        # ReID-specific parameters
        self.reid_weight = getattr(args, "reid_weight", 0.5)
        self.appearance_thresh = getattr(args, "appearance_thresh", 0.25)
        self.proximity_thresh = getattr(args, "proximity_thresh", 0.5)

        LOGGER.info(
            f"ReID tracker initialized: reid_weight={self.reid_weight}, "
            f"appearance_thresh={self.appearance_thresh}, proximity_thresh={self.proximity_thresh}"
        )

    def update(self, results, img=None, reid_features=None):
        """Update tracker with detections and ReID features.

        Args:
            results: Detection results with boxes and scores.
            img: Current frame image (optional).
            reid_features: ReID feature map from model (bs, reid_dim, H, W).

        Returns:
            (np.ndarray): Updated tracks in format (x1, y1, x2, y2, track_id, score, class_id).
        """
        # Standard BYTETracker update if no ReID features
        if reid_features is None:
            return super().update(results, img)

        # Process results
        self.frame_id += 1
        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        scores = results.conf
        bboxes = results.xyxy
        bboxes = np.concatenate([bboxes, np.arange(len(bboxes)).reshape(-1, 1)], axis=-1)
        cls = results.cls

        # Extract ReID features for each detection
        det_reid_features = self._extract_reid_features(bboxes, reid_features, img.shape if img is not None else None)

        # Separate high and low score detections
        remain_inds = scores > self.args.track_high_thresh
        inds_low = scores > self.args.track_low_thresh
        inds_high = scores < self.args.track_high_thresh
        inds_second = np.logical_and(inds_low, inds_high)

        dets_second = bboxes[inds_second]
        dets = bboxes[remain_inds]
        scores_keep = scores[remain_inds]
        scores_second = scores[inds_second]
        cls_keep = cls[remain_inds]
        cls_second = cls[inds_second]

        # Extract ReID features for high/low confidence detections
        reid_first = det_reid_features[remain_inds] if det_reid_features is not None else None
        reid_second = det_reid_features[inds_second] if det_reid_features is not None else None

        # Create detections with ReID features
        detections = self._create_reid_tracks(dets, scores_keep, cls_keep, reid_first)
        detections_second = self._create_reid_tracks(dets_second, scores_second, cls_second, reid_second)

        # Add newly detected tracklets to tracked_stracks
        unconfirmed = []
        tracked_stracks = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        # Association with ReID features
        strack_pool = self.joint_stracks(tracked_stracks, self.lost_stracks)

        # Predict current location with Kalman filter
        self.multi_predict(strack_pool)

        # First association with high score detections (using IoU + ReID)
        dists = self._combined_distance(strack_pool, detections)
        matches, u_track, u_detection = self._matching_cascade(dists, strack_pool, detections)

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections[idet]
            if track.state == "tracked":
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # Second association with low score detections
        detections_left = [detections[i] for i in u_detection]
        stracks_left = [strack_pool[i] for i in u_track if strack_pool[i].state == "tracked"]

        dists = self._combined_distance(stracks_left, detections_second)
        matches, u_track, u_detection_second = self._matching_cascade(dists, stracks_left, detections_second)

        for itracked, idet in matches:
            track = stracks_left[itracked]
            det = detections_second[idet]
            if track.state == "tracked":
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # Handle lost tracks
        for it in u_track:
            track = stracks_left[it]
            if track.state != "lost":
                track.mark_lost()
                lost_stracks.append(track)

        # Deal with unconfirmed tracks
        detections_left = [detections[i] for i in u_detection]
        dists = self._combined_distance(unconfirmed, detections_left)
        matches, u_unconfirmed, u_detection = self._matching_cascade(dists, unconfirmed, detections_left)

        for itracked, idet in matches:
            unconfirmed[itracked].update(detections_left[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])

        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        # Initialize new tracks
        for inew in u_detection:
            track = detections_left[inew]
            if track.score < self.args.new_track_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id)
            activated_stracks.append(track)

        # Update lost tracks
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.args.track_buffer:
                track.mark_removed()
                removed_stracks.append(track)

        # Update tracker state
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == "tracked"]
        self.tracked_stracks = self.joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = self.joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = self.sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = self.sub_stracks(self.lost_stracks, self.removed_stracks)
        self.tracked_stracks, self.lost_stracks = self.remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)
        self.removed_stracks.extend(removed_stracks)

        # Output
        output_stracks = [track for track in self.tracked_stracks if track.is_activated]
        return np.asarray([x.result for x in output_stracks], dtype=np.float32)

    def _extract_reid_features(self, bboxes, reid_features, img_shape):
        """Extract ReID features for each detection from feature map.

        Args:
            bboxes (np.ndarray): Bounding boxes in xyxy format (N, 5+).
            reid_features (torch.Tensor): ReID feature map (1, C, H, W).
            img_shape (tuple): Original image shape (H, W, C).

        Returns:
            (np.ndarray): ReID features for each box (N, reid_dim) or None.
        """
        if reid_features is None or len(bboxes) == 0:
            return None

        # Get feature map dimensions
        _, reid_dim, feat_h, feat_w = reid_features.shape

        if img_shape is None:
            # Assume feature map is same resolution as input
            img_h, img_w = feat_h, feat_w
        else:
            img_h, img_w = img_shape[:2]

        # Scale boxes to feature map size
        scale_x = feat_w / img_w
        scale_y = feat_h / img_h

        features_list = []
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox[:4]

            # Convert to feature map coordinates
            fx1 = int(x1 * scale_x)
            fy1 = int(y1 * scale_y)
            fx2 = int(x2 * scale_x)
            fy2 = int(y2 * scale_y)

            # Clamp to feature map bounds
            fx1 = max(0, min(fx1, feat_w - 1))
            fy1 = max(0, min(fy1, feat_h - 1))
            fx2 = max(0, min(fx2, feat_w - 1))
            fy2 = max(0, min(fy2, feat_h - 1))

            # Extract feature from center of box
            cx = (fx1 + fx2) // 2
            cy = (fy1 + fy2) // 2

            # Get feature vector and normalize
            feat = reid_features[0, :, cy, cx].cpu().numpy()
            feat = feat / (np.linalg.norm(feat) + 1e-6)

            features_list.append(feat)

        return np.array(features_list) if features_list else None

    def _create_reid_tracks(self, dets, scores, cls, reid_features):
        """Create track objects with ReID features.

        Args:
            dets (np.ndarray): Detections (N, 5+).
            scores (np.ndarray): Confidence scores (N,).
            cls (np.ndarray): Class IDs (N,).
            reid_features (np.ndarray): ReID features (N, reid_dim) or None.

        Returns:
            (list): List of BOTrack objects with ReID features.
        """
        if len(dets) == 0:
            return []

        tracks = []
        for i, (det, score, c) in enumerate(zip(dets, scores, cls)):
            track = BOTrack(det[:4], score, c)

            # Add ReID feature if available
            if reid_features is not None:
                track.curr_feat = reid_features[i]

            tracks.append(track)

        return tracks

    def _combined_distance(self, tracks, detections):
        """Compute combined distance using IoU and ReID features.

        Args:
            tracks (list): List of tracks.
            detections (list): List of detections.

        Returns:
            (np.ndarray): Distance matrix (len(tracks), len(detections)).
        """
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)))

        # IoU distance
        from ultralytics.trackers.utils.matching import iou_distance

        iou_dist = iou_distance(tracks, detections)

        # ReID distance (cosine distance)
        reid_dist = np.zeros_like(iou_dist)

        # Check if tracks and detections have ReID features
        has_reid = all(hasattr(t, "curr_feat") and t.curr_feat is not None for t in tracks)
        has_reid = has_reid and all(hasattr(d, "curr_feat") and d.curr_feat is not None for d in detections)

        if has_reid:
            # Extract features
            track_feats = np.array([t.curr_feat for t in tracks])
            det_feats = np.array([d.curr_feat for d in detections])

            # Compute cosine distance (1 - cosine similarity)
            cosine_sim = np.dot(track_feats, det_feats.T)
            reid_dist = 1 - cosine_sim

        # Combine distances: weighted sum
        combined = (1 - self.reid_weight) * iou_dist + self.reid_weight * reid_dist

        return combined

    def _matching_cascade(self, dists, tracks, detections):
        """Perform matching cascade with combined distance.

        Args:
            dists (np.ndarray): Distance matrix.
            tracks (list): List of tracks.
            detections (list): List of detections.

        Returns:
            (tuple): Matches, unmatched tracks, unmatched detections.
        """
        from ultralytics.trackers.utils.matching import linear_assignment

        matches, u_track, u_detection = linear_assignment(dists, thresh=self.proximity_thresh)

        return matches, u_track, u_detection
