import cv2
import numpy as np

class TemplateTracker:
    def __init__(self, update_template=True, learning_rate=0.05, match_threshold=0.5, search_window_scale=2.5):

        self.update_template = update_template
        self.learning_rate = learning_rate
        self.match_threshold = match_threshold
        self.search_window_scale = search_window_scale
        
        self.template = None
        self.w = 0
        self.h = 0
        self.x = 0
        self.y = 0
        self.initialized = False
        
    def init_tracker(self, frame: np.ndarray, bbox: tuple):
        x, y, w, h = [int(v) for v in bbox]
        
        # Ensure ROI coordinates are valid
        h_f, w_f = frame.shape[:2]
        x = max(0, min(x, w_f - 1))
        y = max(0, min(y, h_f - 1))
        w = max(5, min(w, w_f - x))
        h = max(5, min(h, h_f - y))
        
        self.x, self.y, self.w, self.h = x, y, w, h
        
        # Extract template in grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        self.template = gray[y:y+h, x:x+w].copy()
        
        self.initialized = True
        print(f"[TemplateTracker] Initialized at bbox: ({x}, {y}, {w}, {h})")

    def update(self, frame: np.ndarray) -> tuple[bool, tuple]:
        if not self.initialized:
            return False, (0, 0, 0, 0)
            
        h_f, w_f = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        
        cx = self.x + self.w // 2
        cy = self.y + self.h // 2
        
        sw = int(self.w * self.search_window_scale)
        sh = int(self.h * self.search_window_scale)
        
        sx = max(0, cx - sw // 2)
        sy = max(0, cy - sh // 2)
        
        ex = min(w_f, sx + sw)
        ey = min(h_f, sy + sh)
        
        sx = max(0, ex - sw)
        sy = max(0, ey - sh)
        
        search_region = gray[sy:ey, sx:ex]
        
        if search_region.shape[0] < self.h or search_region.shape[1] < self.w:
            search_region = gray
            sx, sy = 0, 0
        try:
            res = cv2.matchTemplate(search_region, self.template, cv2.TM_CCOEFF_NORMED)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        except Exception as e:
            print(f"[TemplateTracker] OpenCV matchTemplate failed: {e}")
            return False, (self.x, self.y, self.w, self.h)
            
        match_score = max_val
        best_loc = max_loc
        
        if match_score < self.match_threshold:
            return False, (self.x, self.y, self.w, self.h)
            
        self.x = sx + best_loc[0]
        self.y = sy + best_loc[1]
        
        if self.update_template and match_score > 0.75:
            current_patch = gray[self.y : self.y + self.h, self.x : self.x + self.w]
            if current_patch.shape == self.template.shape:
                self.template = cv2.addWeighted(
                    self.template, 1.0 - self.learning_rate,
                    current_patch, self.learning_rate,
                    0.0
                )
                
        return True, (self.x, self.y, self.w, self.h)
