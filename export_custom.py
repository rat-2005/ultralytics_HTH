import sys
sys.path.insert(0, "/home/harin/miniproj/ultralytics_HTH")

from ultralytics import YOLO

print("Loading model from local ultralytics module...")
model = YOLO("/home/harin/miniproj/ultralytics_HTH/runs/detect/train/weights/300_e_0.3f/best300e0.3f.pt")
print("Exporting model to NCNN format...")
model.export(format="ncnn")
print("Export completed!")