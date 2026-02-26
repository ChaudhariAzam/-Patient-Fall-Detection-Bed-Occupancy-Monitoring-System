import cv2
from ultralytics import YOLO
import time
 
# Load YOLOv8 models
model1 = YOLO(r'D:\AZAM mm\pateint_fall_rate\position.pt')
model2 = YOLO(r'D:\AZAM mm\pateint_fall_rate\fall.pt')
 
# Class names for each model
Hand_rub_classes = ['Left', 'Right', 'Straight']
cleaning_classes = ['Occupied_Bed', 'Unoccupied_Bed']
# Parameters
min_confidence = 0.6
color_model1 = (255, 0, 0)
color_model2 = (0, 255, 0)
text_size = 1
text_thickness = 2
# Load video stream
video_path = r"CP Plus IP Cam - Google Chrome 2024-08-21 16-40-53.mp4"
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()
# Output video writer
output_path = r'D:\AZAM mm\pateint_fall_rate\output1111111.mp4'
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = 30.0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
 
fall_message = None  # Initialize fall message variable
 
while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video.")
        break  # Exit loop if no frame is read
 
    # Your processing logic...
   
    # Apply second YOLO model for bed occupancy detection
    results2 = model2(frame)
    is_bed_occupied = False
 
    if results2 and hasattr(results2[0], 'boxes') and results2[0].boxes is not None:
        boxes2 = results2[0].boxes.xyxy.cpu().numpy()
        scores2 = results2[0].boxes.conf.cpu().numpy()
        labels2 = results2[0].boxes.cls.cpu().numpy()
 
        for box, score, label in zip(boxes2, scores2, labels2):
            if score >= min_confidence:
                class_name = cleaning_classes[int(label)]
                if class_name == 'Occupied_Bed':
                    is_bed_occupied = True
                # Draw box for bed occupancy
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color_model2, 2)
                cv2.putText(frame, f'{class_name}: {score:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, text_size, color_model2, text_thickness)
 
    # Apply first YOLO model for patient position detection
    results1 = model1(frame)
 
    if results1 and hasattr(results1[0], 'boxes') and results1[0].boxes is not None:
        boxes1 = results1[0].boxes.xyxy.cpu().numpy()
        scores1 = results1[0].boxes.conf.cpu().numpy()
        labels1 = results1[0].boxes.cls.cpu().numpy()
 
        for box, score, label in zip(boxes1, scores1, labels1):
            if score >= min_confidence:
                class_name = Hand_rub_classes[int(label)]
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color_model1, 4)
                cv2.putText(frame, f'{class_name}: {score:.2f}', (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, text_size, color_model1, text_thickness)
 
        # Check for fall condition
        if not is_bed_occupied:
            for box, score, label in zip(boxes1, scores1, labels1):
                if score >= min_confidence:
                    class_name = Hand_rub_classes[int(label)]
                    # Determine fall direction
                    if class_name == 'Left':
                        fall_message = "Patient has fallen to the Left"
                    elif class_name == 'Right':
                        fall_message = "Patient has fallen to the Right"
                    else:
                        fall_message = "Patient has fallen Straight"
 
    # Display the processed frame
    if fall_message:
        cv2.putText(frame, fall_message, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
 
    cv2.imshow('Detection', frame)
# Cleanup
cap.release()
out.release()
cv2.destroyAllWindows()
