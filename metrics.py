from ultralytics import YOLO

model = YOLO("models/helmet_model.pt")

metrics = model.val(
    data="dataset/helmet/data.yaml",
    device="cpu"
)

print("\nHelmet Model Metrics")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)