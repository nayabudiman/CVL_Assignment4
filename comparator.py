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
            return None
            
        frames = np.arange(n_frames)
        

        t_success = [h['success'] for h in template_history[:n_frames]]
        f_success = [h['success'] for h in flow_history[:n_frames]]
        
        ious = []
        cle_errors = []  
        
        for i in range(n_frames):
            b_temp = template_history[i]['bbox']
            b_flow = flow_history[i]['bbox']
            
            iou_val = self.calculate_iou(b_temp, b_flow)
            cle_val = self.calculate_centroid_distance(b_temp, b_flow)
            
            ious.append(iou_val)
            cle_errors.append(cle_val)
            
        ious = np.array(ious)
        cle_errors = np.array(cle_errors)
        

        cle_thresholds = np.arange(0, 51)
        precision_curve = []
        for thresh in cle_thresholds:
            pct_under_thresh = np.sum(cle_errors <= thresh) / n_frames
            precision_curve.append(pct_under_thresh)
        precision_curve = np.array(precision_curve)
        

        iou_thresholds = np.linspace(0.0, 1.0, 21)
        success_curve = []
        for thresh in iou_thresholds:
            pct_above_thresh = np.sum(ious >= thresh) / n_frames
            success_curve.append(pct_above_thresh)
        success_curve = np.array(success_curve)
        
        rate_t_success = (sum(t_success) / n_frames) * 100
        rate_f_success = (sum(f_success) / n_frames) * 100
        
        mean_iou = np.mean(ious)
        mean_cle = np.mean(cle_errors)
        max_cle = np.max(cle_errors)
        
        precision_at_20 = precision_curve[20] * 100
        success_at_05 = success_curve[10] * 100  
        

        dx = iou_thresholds[1] - iou_thresholds[0]
        success_auc = float(np.sum((success_curve[:-1] + success_curve[1:]) / 2.0) * dx)
        
        cle_diffs = np.diff(cle_errors)
        mean_drift_velocity = np.mean(np.abs(cle_diffs))
        
        divergence_frame = -1
        for i in range(n_frames):
            if ious[i] < 0.1:
                divergence_frame = i
                break
                
        t_failure_frame = -1
        for i, val in enumerate(t_success):
            if not val:
                t_failure_frame = i
                break
                
        f_failure_frame = -1
        for i, val in enumerate(f_success):
            if not val:
                f_failure_frame = i
                break

        # ---------------- PLOTTING ----------------
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        fig, axs = plt.subplots(3, 1, figsize=(10, 14))
        
        color = '#2ecc71'
        axs[0].set_title('Tracking Spatial Divergence Over Time', fontsize=14, fontweight='bold', pad=12)
        axs[0].set_xlabel('Video Frame Index', fontsize=11, fontweight='semibold')
        axs[0].set_ylabel('Bounding Box Overlap (IoU)', color=color, fontsize=11, fontweight='semibold')
        line1 = axs[0].plot(frames, ious, label='Bbox IoU', color=color, linewidth=2, alpha=0.8)
        axs[0].tick_params(axis='y', labelcolor=color)
        axs[0].grid(True, linestyle=':', alpha=0.6)
        axs[0].set_ylim(-0.05, 1.05)
        
        ax0_right = axs[0].twinx()
        color_right = '#e74c3c'
        ax0_right.set_ylabel('Center Location Error (pixels)', color=color_right, fontsize=11, fontweight='semibold')
        line2 = ax0_right.plot(frames, cle_errors, label='CLE (Centroid Distance)', color=color_right, linewidth=2, alpha=0.8)
        ax0_right.tick_params(axis='y', labelcolor=color_right)
        ax0_right.grid(False) # Turn off grid for second axis to avoid overlapping grids
        
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        axs[0].legend(lines, labels, loc='center left', frameon=True, facecolor='white', edgecolor='none')
        
        if divergence_frame != -1:
            axs[0].axvline(divergence_frame, color='#e67e22', linestyle='--', alpha=0.7)
            axs[0].text(divergence_frame + 2, 0.5, f'Divergence Point\n(Frame {divergence_frame})', 
                        color='#d35400', fontsize=9, fontweight='semibold')
            
        axs[1].plot(cle_thresholds, precision_curve * 100, color='#3498db', linewidth=2.5, 
                     label=f'CLE Precision (CLE <= 20px: {precision_at_20:.1f}%)')
        axs[1].axvline(20, color='#7f8c8d', linestyle=':', label='20px OTB Threshold')
        axs[1].axhline(precision_at_20, color='#3498db', linestyle='--', alpha=0.5)
        axs[1].set_title('OTB Precision Curve', fontsize=13, fontweight='bold')
        axs[1].set_xlabel('Location Error Threshold (pixels)', fontsize=11, fontweight='semibold')
        axs[1].set_ylabel('Precision (percentage of frames) (%)', fontsize=11, fontweight='semibold')
        axs[1].set_xlim(0, 50)
        axs[1].set_ylim(-5, 105)
        axs[1].legend(loc='lower right', frameon=True, facecolor='white', edgecolor='none')
        axs[1].grid(True, linestyle=':', alpha=0.6)
        
        axs[2].plot(iou_thresholds, success_curve * 100, color='#9b59b6', linewidth=2.5, 
                     label=f'Success Rate (AUC: {success_auc:.3f}, IoU >= 0.5: {success_at_05:.1f}%)')
        axs[2].axvline(0.5, color='#7f8c8d', linestyle=':', label='0.5 IoU PASCAL Threshold')
        axs[2].axhline(success_at_05, color='#9b59b6', linestyle='--', alpha=0.5)
        axs[2].set_title('OTB Success Curve', fontsize=13, fontweight='bold')
        axs[2].set_xlabel('Overlap Threshold (IoU)', fontsize=11, fontweight='semibold')
        axs[2].set_ylabel('Success Rate (%)', fontsize=11, fontweight='semibold')
        axs[2].set_xlim(0.0, 1.0)
        axs[2].set_ylim(-5, 105)
        axs[2].legend(loc='lower left', frameon=True, facecolor='white', edgecolor='none')
        axs[2].grid(True, linestyle=':', alpha=0.6)
        
        plt.tight_layout()
        plot_path = os.path.join(self.output_dir, 'tracking_comparison.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
       
