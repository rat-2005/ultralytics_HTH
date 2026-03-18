import os
# Suppress Qt font and Wayland warnings from OpenCV
os.environ["QT_LOGGING_RULES"] = "*=false"
os.environ["OPENCV_LOG_LEVEL"] = "FATAL"

import pyrealsense2 as rs
import numpy as np
import cv2
from ultralytics import YOLO
import threading
import time

# --- CONFIGURATION ---
MODEL_PATH = "/home/harin/miniproj/ultralytics_HTH/runs/detect/train/weights/300_e_0.3f/best300e0.3f_ncnn_model"  # <--- UPDATED TO NEW NCNN MODEL
CONF_THRESHOLD = 0.3    # Minimum confidence to show a detection
WIDTH, HEIGHT = 424, 240 # Small, high-speed resolution for Pi 5

# 1. Initialize YOLO
print("Loading model and class names...")
model = YOLO(MODEL_PATH)
class_names = model.names 

# 2. Configure RealSense
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, 30)

print("Starting Camera...")
profile = pipeline.start(config)
align = rs.align(rs.stream.color)

# Get depth scale for thread-safe distance calculation on numpy arrays
depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()

# --- THREADING VARIABLES ---
frame_to_infer = None
depth_to_infer = None
latest_results = []
inference_lock = threading.Lock()
stop_thread = False
yolo_fps = 0

def inference_thread():
    global frame_to_infer, depth_to_infer, latest_results, stop_thread, yolo_fps
    
    fps_start_time = time.time()
    fps_frame_count = 0
    
    while not stop_thread:
        inference_lock.acquire()
        # If no frame is available to process, release lock and wait
        if frame_to_infer is None or depth_to_infer is None:
            inference_lock.release()
            time.sleep(0.01)
            continue
            
        # Copy the frames so we can release the lock quickly
        color_img = frame_to_infer.copy()
        depth_img = depth_to_infer.copy()
        
        # Set to None so we wait for a fresh frame from the camera next time
        frame_to_infer = None 
        inference_lock.release()
        
        # 3. YOLO Inference (Runs in background)
        results = model(color_img, conf=CONF_THRESHOLD, imgsz=320, verbose=False)
        
        new_results = []
        for result in results:
            for box in result.boxes:
                conf = float(box.conf[0])
                class_id = int(box.cls[0])
                object_name = class_names[class_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                
                # Calculate Distance from depth numpy array
                dist_samples = []
                for i in range(-1, 2):
                    for j in range(-1, 2):
                        if 0 <= cx + i < WIDTH and 0 <= cy + j < HEIGHT:
                            # Use depth_scale to convert raw Z16 value to meters
                            d = depth_img[cy + j, cx + i] * depth_scale
                            if d > 0: dist_samples.append(d)
                
                distance = np.median(dist_samples) if dist_samples else 0
                new_results.append((x1, y1, x2, y2, cx, cy, conf, object_name, distance))
                
        # Update shared results safely
        inference_lock.acquire()
        latest_results = new_results
        inference_lock.release()
        
        # Calculate YOLO FPS
        fps_frame_count += 1
        current_time = time.time()
        if current_time - fps_start_time >= 1.0:
            yolo_fps = fps_frame_count / (current_time - fps_start_time)
            fps_frame_count = 0
            fps_start_time = current_time

# Start the background inference thread
thread = threading.Thread(target=inference_thread)
thread.start()

# Camera FPS calculation variables
cam_start_time = time.time()
cam_frame_count = 0
cam_fps = 0

try:
    while True:
        # Camera FPS timing (start of frame)
        current_time = time.time()
        cam_frame_count += 1
        
        if current_time - cam_start_time >= 1.0:
            cam_fps = cam_frame_count / (current_time - cam_start_time)
            cam_frame_count = 0
            cam_start_time = current_time

        # Get frames
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        # Convert to numpy
        img = np.asanyarray(color_frame.get_data())
        depth_img = np.asanyarray(depth_frame.get_data())

        # Safely pass fresh frames to inference thread and get the latest known boxes
        inference_lock.acquire()
        frame_to_infer = img
        depth_to_infer = depth_img
        current_results = latest_results.copy()
        inference_lock.release()

        # 4. Process all detections (draw the boxes)
        for (x1, y1, x2, y2, cx, cy, conf, object_name, distance) in current_results:
            color = (0, 255, 0) # Green box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # Create label: "Name: Distance (Conf)"
            label = f"{object_name.capitalize()}: {distance:.2f}m ({conf:.2f})"
            
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - 20), (x1 + w, y1), color, -1)
            cv2.putText(img, label, (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.circle(img, (cx, cy), 3, (0, 0, 255), -1)

        # 5. Draw FPS on screen
        cv2.putText(img, f"Camera FPS: {cam_fps:.1f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(img, f"YOLO FPS: {yolo_fps:.1f}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

        # 6. Final Output
        cv2.imshow("RealSense Pi 5 Detection", img)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    print("Stopping threads and closing...")
    stop_thread = True
    thread.join()
    pipeline.stop()
    cv2.destroyAllWindows()
