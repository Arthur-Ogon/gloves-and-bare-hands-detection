from ultralytics import YOLO
import torch


def train():
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Usando device: {device}")

    model = YOLO("yolov8n.pt")

    model.train(
        data="data/data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,          
        device=device,
        name="glove",
        patience=20,
        cache=False,     
        seed=42,
        hsv_h=0.01,
        hsv_s=0.5,
        workers=4,     
    )

    metrics = model.val()
    print(metrics)

    print('Treinamento finalizado!')


if __name__ == "__main__":
    train()