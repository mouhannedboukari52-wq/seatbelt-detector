
from ultralytics import YOLO

# Load a small pretrained YOLO model
model = YOLO("yolo26n.pt")

# Run inference using your NVIDIA GPU
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    device=0,
    imgsz=640,
    save=True
)

print("Inference completed successfully!")

