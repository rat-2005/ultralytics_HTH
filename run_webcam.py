import cv2
from ultralytics import YOLO

def main():
    # Load the custom architecture: nc=3, width=0.377 (~3.89M parameters)
    # This model follows the paper's target while using the modern Ultralytics decoupled head.
    yaml_path = 'ultralytics/cfg/models/v5/yolov5-ghost-ca-bifpn.yaml'
    print(f"Loading custom model architecture from {yaml_path}...")
    path="runs/strong_3/best.pt"
    model = YOLO(path)

    # Initialize the webcam
    # 0 is typically the built-in webcam. Change to 1, 2, etc., if using an external USB camera.
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Successfully opened webcam. Press 'q' to quit the application.")

    while True:
        # Read a frame from the webcam
        success, frame = cap.read()

        if success:
            # Run YOLO inference on the frame (without show=True)
            results = model.predict(source=frame, conf=0.25)
            
            # Plot the annotations on the frame natively
            annotated_frame = results[0].plot()
            
            # Show the frame in a stable OpenCV window
            cv2.imshow("Webcam Inference", annotated_frame)
            
            # Wait for a 1ms frame delay. If 'q' is pressed, exit.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            print("Failed to capture frame from webcam. Exiting...")
            break

    # Release the webcam capture object and close all OpenCV windows
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
