from ultralytics import YOLO

def evaluate_model():
    
    model = YOLO('runs/detect/shapes_detection4/weights/best.pt')
    
  
    metrics = model.val()
    print(metrics.box.map)    
    print(metrics.box.map50)  
    print(metrics.box.map75)  
    
    
    for metric, value in metrics.results_dict.items():
        print(f"{metric}: {value}")

if __name__ == '__main__':
    evaluate_model()