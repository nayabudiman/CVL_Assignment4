import cv2
import numpy as np

class OpticalFlowTracker:
    def __init__(self, max_corners=40, quality_level=0.01, min_distance=7, min_points=8):
        self.min_points = min_points
    
        self.feature_params = dict(
            maxCorners=max_corners,
            qualityLevel=quality_level,
            minDistance=min_distance,
            blockSize=7
        )
        
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        self.prev_gray = None
        self.prev_points = None
        self.x = 0.0
        self.y = 0.0
        self.w = 0
        self.h = 0
        self.initialized = False
        
    def _detect_features_in_roi(self, gray_frame: np.ndarray) -> np.ndarray:
        h_f, w_f = gray_frame.shape[:2]
        x, y, w, h = int(self.x), int(self.y), int(self.w), int(self.h)
        
        x = max(0, min(x, w_f - 1))
        y = max(0, min(y, h_f - 1))
        w = max(5, min(w, w_f - x))
        h = max(5, min(h, h_f - y))
        
        mask = np.zeros_like(gray_frame)
        mask[y:y+h, x:x+w] = 255
        
        points = cv2.goodFeaturesToTrack(gray_frame, mask=mask, **self.feature_params)
        return points

    def init_tracker(self, frame: np.ndarray, bbox: tuple):
        x, y, w, h = [float(v) for v in bbox]
        self.x, self.y, self.w, self.h = x, y, int(w), int(h)
        
        self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        points = self._detect_features_in_roi(self.prev_gray)
        
        if points is not None and len(points) > 0:
            self.prev_points = points
            self.initialized = True
            print(f"[OpticalFlowTracker] Initialized with {len(points)} keypoints at bbox: ({self.x:.1f}, {self.y:.1f}, {self.w}, {self.h})")
        else:
            self.prev_points = None
            self.initialized = False
            print("[OpticalFlowTracker] Warning: No features found in initial ROI. Tracker could not start.")

    def update(self, frame: np.ndarray) -> tuple[bool, tuple]:
        if not self.initialized or self.prev_points is None:
            return False, (self.x, self.y, self.w, self.h)
            
        h_f, w_f = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        
        try:
            next_points, status, err = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_points, None, **self.lk_params
            )
        except Exception as e:
            print(f"[OpticalFlowTracker] LK Optical Flow failed: {e}")
            return False, (self.x, self.y, self.w, self.h)
            
        if next_points is None or status is None:
            return False, (self.x, self.y, self.w, self.h)
        valid = (status == 1).reshape(-1)
        good_prev = self.prev_points[valid]
        good_next = next_points[valid]
        
        if len(good_next) < 3:
            return False, (self.x, self.y, self.w, self.h)
            
        displacements = good_next - good_prev
        
        dxs = displacements[:, 0, 0]
        dys = displacements[:, 0, 1]
        dx_median = float(np.median(dxs))
        dy_median = float(np.median(dys))
        
        self.x += dx_median
        self.y += dy_median
        
        self.x = max(0.0, min(self.x, float(w_f - self.w)))
        self.y = max(0.0, min(self.y, float(h_f - self.h)))
        
        points_to_track = good_next
        if len(good_next) < self.min_points:
            new_pts = self._detect_features_in_roi(gray)
            if new_pts is not None and len(new_pts) > 0:
                points_to_track = new_pts
                
        self.prev_gray = gray
        self.prev_points = points_to_track.copy()
        
        return True, (int(self.x), int(self.y), self.w, self.h)
