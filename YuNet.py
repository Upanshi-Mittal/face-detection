import cv2 as cv

# Load YuNet face detector
model = cv.FaceDetectorYN.create(
    "face and object detection/face_detection_yunet_2023mar.onnx",  # from OpenCV Zoo
    "",
    (320, 320),  # input size
    0.9,  # score threshold
    0.3,  # nms threshold
    5000  # top_k
)

cap = cv.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    model.setInputSize((w, h))

    _, faces = model.detect(frame)
    if faces is not None:
        for face in faces:
            box = face[:4].astype(int)  # x,y,w,h
            cv.rectangle(frame, (box[0], box[1]), 
                         (box[0]+box[2], box[1]+box[3]), 
                         (0,255,0), 2)
            
            if face is not None:
                cv.putText(frame, f"{face[4]:.2f}", (box[0], box[1]-10), 
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    cv.imshow("YuNet Face Detection", frame)
    if cv.waitKey(1) & 0xFF == 27:
        break
cap.release()
cv.destroyAllWindows()