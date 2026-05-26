import os
import sys
import time
import argparse
import cv2
import psutil
import numpy as np
from data_loader import download_sample_video
from trackers.template_tracker import TemplateTracker
from trackers.optical_flow_tracker import OpticalFlowTracker
from analysis.comparator import TrackingComparator

DEFAULT_PEDESTRIAN_ROI = (272, 190, 36, 100)

def parse_args():
    parser = argparse.ArgumentParser(description="Object Tracking Benchmarking: Template Matching vs Optical Flow")
    parser.add_argument(
        "--video", 
        type=str, 
        default=None, 
        help="Path to input video file. If not provided, the default OpenCV vtest.avi will be downloaded."
    )
    parser.add_argument(
        "--interactive", 
        action="store_true", 
        help="Enables interactive ROI selection in the first frame. Default is a pre-defined pedestrian ROI."
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="data/tracking_output.mp4", 
        help="Path to save the output comparison video."
    )
    parser.add_argument(
        "--limit-frames",
        type=int,
        default=250,
        help="Limit number of frames to run benchmarks on (vtest.avi is 795 frames, 250 is plenty for comparison)."
    )
    return parser.parse_args()

def run_isolated_benchmark(video_path: str, tracker_type: str, roi: tuple, limit_frames: int) -> list:
    print(f"\n[Benchmark] Running isolated benchmark for: {tracker_type}...")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video file: {video_path}")
        sys.exit(1)
        
    ret, first_frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read initial frame.")
        sys.exit(1)
        
    if tracker_type == "Template Matching":
        tracker = TemplateTracker(update_template=True, learning_rate=0.05)
    elif tracker_type == "Optical Flow (LK)":
        tracker = OpticalFlowTracker(max_corners=35, min_points=8)
    else:
        raise ValueError(f"Unknown tracker type: {tracker_type}")
        
    tracker.init_tracker(first_frame, roi)
    history = []
    process = psutil.Process()
    process.cpu_percent()
    time.sleep(0.01)
    
    frame_idx = 0
    history.append({
        'frame_idx': frame_idx,
        'bbox': roi,
        'success': True,
        'fps': 30.0, # Dummy initial FPS
        'cpu': process.cpu_percent(),
        'mem': process.memory_info().rss / (1024 * 1024) # MB
    })
    
    while True:
        ret, frame = cap.read()
        if not ret or frame_idx >= limit_frames:
            break
            
        frame_idx += 1
        start_time = time.perf_counter()
        success, bbox = tracker.update(frame)
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        fps = 1.0 / elapsed if elapsed > 0 else 999.0
        cpu_usage = process.cpu_percent()
        mem_rss = process.memory_info().rss / (1024 * 1024) # MB
        
        history.append({
            'frame_idx': frame_idx,
            'bbox': bbox,
            'success': success,
            'fps': fps,
            'cpu': cpu_usage,
            'mem': mem_rss
        })
        
        if frame_idx % 50 == 0:
            print(f"  Processed {frame_idx} frames... (Current FPS: {fps:.1f})")
            
    cap.release()
    print(f"[Benchmark] Completed {tracker_type} profiling.")
    return history

def create_visualization_video(video_path: str, output_path: str, t_history: list, f_history: list, initial_roi: tuple, interactive: bool):
    print(f"\n[Visualization] Exporting tracking comparison video to: {output_path}...")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        return
        
    ret, frame = cap.read()
    if not ret:
        cap.release()
        return
        
    h_f, w_f = frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 30.0, (w_f, h_f))
    
    frame_idx = 0
    show_gui = interactive
    
    if show_gui:
        print("[Visualization] Interactive mode: Press 'q' in the window to close the visualization early.")
        cv2.namedWindow("Object Tracking Comparison", cv2.WINDOW_AUTOSIZE)
        
    while True:
        t_state = t_history[frame_idx] if frame_idx < len(t_history) else None
        f_state = f_history[frame_idx] if frame_idx < len(f_history) else None
        if t_state and t_state['success']:
            tx, ty, tw, th = [int(v) for v in t_state['bbox']]
            cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), (255, 255, 0), 2)
            cv2.putText(frame, f"Template: {t_state['fps']:.1f} FPS", (tx, max(15, ty - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        if f_state and f_state['success']:
            fx, fy, fw, fh = [int(v) for v in f_state['bbox']]
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (200, 0, 255), 2)
            cv2.putText(frame, f"OptFlow: {f_state['fps']:.1f} FPS", (fx, fy + fh + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 0, 255), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (10, 10), (250, 80), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (250, 80), (150, 150, 150), 1)
        cv2.putText(frame, f"Frame: {frame_idx}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        t_fps_val = t_state['fps'] if t_state else 0.0
        f_fps_val = f_state['fps'] if f_state else 0.0
        cv2.putText(frame, f"Template: {t_fps_val:.1f} FPS (Cyan)", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, f"OptFlow: {f_fps_val:.1f} FPS (Magenta)", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 0, 255), 1, cv2.LINE_AA)
        out.write(frame)
        if show_gui:
            cv2.imshow("Object Tracking Comparison", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                show_gui = False
                cv2.destroyAllWindows()

        ret, frame = cap.read()
        if not ret or frame_idx >= max(len(t_history), len(f_history)) - 1:
            break
            
        frame_idx += 1
        
    cap.release()
    out.release()
    if show_gui:
        cv2.destroyAllWindows()
    print("[Visualization] Export completed.")

def select_initial_roi(video_path: str, interactive: bool) -> tuple:
    
    if not interactive:
        print(f"[INFO] Using pre-defined pedestrian bounding box: {DEFAULT_PEDESTRIAN_ROI}")
        return DEFAULT_PEDESTRIAN_ROI
        
    print("[INFO] Interactive Mode active. Select ROI in the GUI window.")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        sys.exit(1)
        
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("[ERROR] Failed to read video frame for ROI selection.")
        sys.exit(1)
        
    window_name = "Select ROI - Press ENTER or SPACE to confirm, ESC to cancel"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    bbox = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(window_name)
    cv2.destroyAllWindows()
    
    # cv2.selectROI returns (0,0,0,0) if cancelled
    if bbox == (0, 0, 0, 0) or bbox[2] == 0 or bbox[3] == 0:
        print("[INFO] ROI selection cancelled. Defaulting to pre-defined pedestrian ROI.")
        return DEFAULT_PEDESTRIAN_ROI
        
    print(f"[INFO] Selected bounding box: {bbox}")
    return bbox

def main():
    args = parse_args()
    
    if args.video is None:
        try:
            video_path = download_sample_video()
        except Exception as e:
            print(f"[ERROR] Failed to source default video dataset: {e}")
            sys.exit(1)
    else:
        video_path = args.video
        if not os.path.exists(video_path):
            print(f"[ERROR] Specified video file does not exist: {video_path}")
            sys.exit(1)
            
    print(f"[INFO] Using video source: {video_path}")
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    roi = select_initial_roi(video_path, args.interactive)
    
    t_history = run_isolated_benchmark(video_path, "Template Matching", roi, args.limit_frames)
    f_history = run_isolated_benchmark(video_path, "Optical Flow (LK)", roi, args.limit_frames)
    
    create_visualization_video(video_path, args.output, t_history, f_history, roi, args.interactive)
    
    comparator = TrackingComparator(output_dir="analysis")

if __name__ == "__main__":
    main()
