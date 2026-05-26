import os
import json
import numpy as np
import matplotlib.pyplot as plt

class TrackingComparator:

    def __init__(self, output_dir="analysis"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
    def calculate_iou(self, bbox1: tuple, bbox2: tuple) -> float:
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        x1_min, y1_min, x1_max, y1_max = x1, y1, x1 + w1, y1 + h1
        x2_min, y2_min, x2_max, y2_max = x2, y2, x2 + w2, y2 + h2
        
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        inter_w = max(0, inter_x_max - inter_x_min)
        inter_h = max(0, inter_y_max - inter_y_min)
        inter_area = inter_w * inter_h
        
        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area
        
        if union_area <= 0:
            return 0.0
            
        return float(inter_area / union_area)
        
    def calculate_centroid_distance(self, bbox1: tuple, bbox2: tuple) -> float:

        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        cx1 = x1 + w1 / 2.0
        cy1 = y1 + h1 / 2.0
        
        cx2 = x2 + w2 / 2.0
        cy2 = y2 + h2 / 2.0
        
        distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
        return float(distance)

    def generate_comparison_report(self, template_history: list, flow_history: list):

        n_frames = min(len(template_history), len(flow_history))
        if n_frames == 0:
            print("[Comparator] Error: Histories are empty. Cannot compare.")
            return
            
        frames = np.arange(n_frames)
        
        t_fps = [h['fps'] for h in template_history[:n_frames]]
        f_fps = [h['fps'] for h in flow_history[:n_frames]]
        
        t_success = [h['success'] for h in template_history[:n_frames]]
        f_success = [h['success'] for h in flow_history[:n_frames]]
        
        t_cpu = [h.get('cpu', 0.0) for h in template_history[:n_frames]]
        f_cpu = [h.get('cpu', 0.0) for h in flow_history[:n_frames]]
        
        t_mem = [h.get('mem', 0.0) for h in template_history[:n_frames]]
        f_mem = [h.get('mem', 0.0) for h in flow_history[:n_frames]]
        
        ious = []
        distances = []
        
        for i in range(n_frames):
            b_temp = template_history[i]['bbox']
            b_flow = flow_history[i]['bbox']
            
            # IoU and distance only make sense if both tracked successfully in that frame
            if template_history[i]['success'] and flow_history[i]['success']:
                ious.append(self.calculate_iou(b_temp, b_flow))
                distances.append(self.calculate_centroid_distance(b_temp, b_flow))
            else:
                ious.append(0.0)
                distances.append(-1.0) 
                
        ious = np.array(ious)
        distances = np.array(distances)
        
        avg_t_fps = np.mean(t_fps)
        avg_f_fps = np.mean(f_fps)
        
        rate_t_success = (sum(t_success) / n_frames) * 100
        rate_f_success = (sum(f_success) / n_frames) * 100
        
        valid_idx = (distances != -1.0)
        mean_iou = np.mean(ious[valid_idx]) if np.any(valid_idx) else 0.0
        mean_distance = np.mean(distances[valid_idx]) if np.any(valid_idx) else 0.0
        
        avg_t_cpu = np.mean(t_cpu)
        avg_f_cpu = np.mean(f_cpu)
        
        max_t_mem = np.max(t_mem) - template_history[0].get('mem', 0.0)
        max_f_mem = np.max(f_mem) - flow_history[0].get('mem', 0.0)
        
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
        
        # Plot 1: FPS
        axs[0].plot(frames, t_fps, label='Template Matching', color='#007acc', alpha=0.8, linewidth=2)
        axs[0].plot(frames, f_fps, label='Lucas-Kanade Optical Flow', color='#e056fd', alpha=0.8, linewidth=2)
        axs[0].axhline(avg_t_fps, color='#005999', linestyle='--', label=f'Avg Template ({avg_t_fps:.1f} FPS)')
        axs[0].axhline(avg_f_fps, color='#b82bbd', linestyle='--', label=f'Avg Optical Flow ({avg_f_fps:.1f} FPS)')
        axs[0].set_ylabel('Processing Speed (FPS)', fontsize=11, fontweight='semibold')
        axs[0].set_title('Tracking Performance: Template Matching vs Optical Flow', fontsize=14, fontweight='bold', pad=15)
        axs[0].legend(loc='upper right', frameon=True, facecolor='white', edgecolor='none')
        axs[0].grid(True, linestyle=':', alpha=0.6)
        
        # Plot 2 : IoU
        axs[1].plot(frames, ious, label='Bbox IoU', color='#2ecc71', linewidth=2)
        axs[1].axhline(mean_iou, color='#27ae60', linestyle='--', label=f'Mean IoU ({mean_iou:.2f})')
        axs[1].set_ylabel('Intersection over Union (IoU)', fontsize=11, fontweight='semibold')
        axs[1].legend(loc='lower left', frameon=True, facecolor='white', edgecolor='none')
        axs[1].grid(True, linestyle=':', alpha=0.6)
        axs[1].set_ylim(-0.05, 1.05)
        
        # Plot 3: Centroid Distance
        valid_frames = frames[valid_idx]
        valid_dist = distances[valid_idx]
        axs[2].plot(valid_frames, valid_dist, label='Centroid Separation', color='#e74c3c', linewidth=2)
        if len(valid_dist) > 0:
            axs[2].axhline(mean_distance, color='#c0392b', linestyle='--', label=f'Mean Distance ({mean_distance:.1f} px)')
        axs[2].set_ylabel('Centroid Distance (pixels)', fontsize=11, fontweight='semibold')
        axs[2].set_xlabel('Video Frame Index', fontsize=11, fontweight='semibold')
        axs[2].legend(loc='upper left', frameon=True, facecolor='white', edgecolor='none')
        axs[2].grid(True, linestyle=':', alpha=0.6)
        
        plt.tight_layout()
        plot_path = os.path.join(self.output_dir, 'tracking_comparison.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        

        report_text = f"""========================================================================
OBJECT TRACKING BENCHMARK REPORT
========================================================================
Comparison of Template-Based vs Optical Flow-Based Tracking Algorithms.
Tested Frames: {n_frames} frames

1. PROCESSING SPEED (FPS)
------------------------------------------------------------------------
* Template Matching:
  - Average Speed: {avg_t_fps:.2f} FPS
  - Min Speed:     {np.min(t_fps):.2f} FPS
  - Max Speed:     {np.max(t_fps):.2f} FPS
  
* Optical Flow (Lucas-Kanade):
  - Average Speed: {avg_f_fps:.2f} FPS
  - Min Speed:     {np.min(f_fps):.2f} FPS
  - Max Speed:     {np.max(f_fps):.2f} FPS

Speed analysis: Optical flow processes sparse keypoints and computes displacements, 
whereas template matching does 2D grid correlations. 

2. ROBUSTNESS & ACCURACY
------------------------------------------------------------------------
* Bounding Box Agreement:
  - Mean Intersection over Union (IoU): {mean_iou:.3f} (Ideal = 1.0)
  - Mean Centroid Distance Deviation:  {mean_distance:.2f} pixels
  
* Tracker Stability (Success Rate):
  - Template Matching Success Rate:    {rate_t_success:.1f}% ({sum(t_success)}/{n_frames} frames)
  - Optical Flow Success Rate:        {rate_f_success:.1f}% ({sum(f_success)}/{n_frames} frames)

3. COMPUTATIONAL RESOURCE UTILIZATION
------------------------------------------------------------------------
* Average CPU Utilization:
  - Template Matching: {avg_t_cpu:.2f}%
  - Optical Flow:     {avg_f_cpu:.2f}%
  
* Peak Memory Growth:
  - Template Matching: {max_t_mem:.2f} MB
  - Optical Flow:     {max_f_mem:.2f} MB

4. THEORETICAL COMPLEXITY ANALYSIS
------------------------------------------------------------------------
* Template Matching:
  - Time Complexity: O(W * H * w * h) per frame where (W, H) is search region 
    and (w, h) is template size. Restricting to local search space reduces W & H,
    making it O(s_w * s_h * w * h), which scales heavily with template dimensions.
  - Spatial Memory: O(w * h) for storing the patch.
  - Limitations: Highly sensitive to target scale changes, out-of-plane rotations, 
    and fast appearance changes unless the template is blended dynamically.

* Sparse Lucas-Kanade Optical Flow:
  - Time Complexity: O(N * K^2) where N is number of keypoints and K is LK window 
    size (typically 15x15). Since N is small (e.g., 20-40), LK flow is extremely fast
    and independent of frame or template size.
  - Spatial Memory: O(N) to store coordinate positions.
  - Limitations: Subject to the "brightness constancy assumption" and "aperture problem".
    Requires features with high spatial gradients (corners) to track reliably.
    Can experience drift if keypoints are occluded or if there is rapid out-of-plane motion.

Report generated on: 2026-05-26
Results plot saved to: {plot_path}
========================================================================"""

        report_path = os.path.join(self.output_dir, 'report.txt')
        with open(report_path, 'w') as file:
            file.write(report_text)
            
        print("\n" + report_text)
        return report_path
