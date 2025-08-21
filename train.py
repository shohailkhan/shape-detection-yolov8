from ultralytics import YOLO
import os

def train_yolo():
    
    model = YOLO('yolov8n.pt')  
   
    results = model.train(
        data='data/shapes.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        name='shapes_detection',
        save=True,
        save_period=10,
        device='0' 
    )
    
   
    model.export(format='onnx')

if __name__ == '__main__':
    train_yolo()