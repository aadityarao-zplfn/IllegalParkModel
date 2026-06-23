import numpy as np
from ultralytics import YOLO

# COCO class ids for vehicles
VEHICLE_CLASSES = {2, 3, 5, 7}  # car, motorcycle, bus, truck


class VehicleDetector:
    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.35):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """
        Returns Nx5 array of [x1, y1, x2, y2, confidence] for each detected vehicle.
        Frame is a BGR numpy array (from cv2.imread / VideoCapture).
        """
        results = self.model(frame, verbose=False, conf=self.conf_threshold)[0]
        boxes = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASSES:
                continue
            conf = float(box.conf[0])
            if conf < self.conf_threshold:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append([x1, y1, x2, y2, conf])
        return np.array(boxes, dtype=float) if boxes else np.empty((0, 5), dtype=float)
