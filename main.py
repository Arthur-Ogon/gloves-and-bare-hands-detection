from ultralytics import YOLO


def train():
    model = YOLO("yolov8n.pt")

    model.train(
        data="data/data.yaml",   # relativo à pasta onde você roda o script
        epochs=100,
        imgsz=640,
        batch=8,
        name="gloverotation_paper_surgical"
    )

    print('Treinamento finalizado!')

if __name__ == "__main__":
    train()