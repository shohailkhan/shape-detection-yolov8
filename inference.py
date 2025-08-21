from ultralytics import YOLO
import cv2
import os
import argparse

class ShapeDetector:
    def __init__(self, model_path, conf_thres=0.9):
        self.model = YOLO(model_path)
        self.conf_thres = conf_thres
    
    def process_frame(self, frame):
        """Process a single frame with confidence filtering"""
        results = self.model(frame)
        processed_frames = []
        
        for result in results:
            
            high_conf_boxes = [box for box in result.boxes if float(box.conf) > self.conf_thres]
            
            if high_conf_boxes:
                result.boxes = high_conf_boxes
                annotated_frame = result.plot()
                processed_frames.append(annotated_frame)
                
               
                for box in high_conf_boxes:
                    print(f"Detected {self.model.names[int(box.cls)]} with confidence {float(box.conf):.2f}")
            else:
                print("No high-confidence detections")
                processed_frames.append(frame)
                
        return processed_frames

def image_mode(image_path, output_dir, detector):
    """Process single image"""
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    
    processed_frames = detector.process_frame(frame)
    
    os.makedirs(output_dir, exist_ok=True)
    for i, pframe in enumerate(processed_frames):
        output_path = os.path.join(output_dir, f'result_{i}.jpg')
        cv2.imwrite(output_path, pframe)
        cv2.imshow('Detection', pframe)
        cv2.waitKey(0)
    cv2.destroyAllWindows()

def camera_mode(detector, camera_index=0):
    """Real-time camera processing"""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise IOError("Cannot open webcam")
    
    print("Press 'q' to quit camera mode")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        processed_frames = detector.process_frame(frame)
        for pframe in processed_frames:
            cv2.imshow('Live Detection', pframe)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['image', 'camera'], required=True,
                      help="'image' for file processing or 'camera' for live detection")
    parser.add_argument('--image_path', type=str, help="Path to input image (required for image mode)")
    parser.add_argument('--output_dir', type=str, default='output',
                      help="Output directory for image results")
    parser.add_argument('--conf_thres', type=float, default=0.9,
                      help="Confidence threshold (0-1)")
    parser.add_argument('--camera_index', type=int, default=0,
                      help="Camera device index (usually 0 for built-in webcam)")
    args = parser.parse_args()

    detector = ShapeDetector('runs/detect/shapes_detection4/weights/best.pt', args.conf_thres)

    if args.mode == 'image':
        if not args.image_path:
            parser.error("--image_path is required in image mode")
        image_mode(args.image_path, args.output_dir, detector)
    else:
        camera_mode(detector, args.camera_index)