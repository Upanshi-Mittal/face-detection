import cv2
import time 
face_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalcatface_extended.xml")
eye_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_eye.xml")
smile_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_smile.xml")
body_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_fullbody.xml")
cap=cv2.VideoCapture(0)
#only for face detection
'''
while True:
    ret,frame=cap.read()
    if ret==False:
        break
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    faces=face_cascade.detectMultiScale(gray,1.1,6)

    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,100,0),4)
    cv2.imshow("Frame",frame)
    if cv2.waitKey(1)&0xff==ord('q'):
        break
cap.release()
cv2.destroyAllWindows()'''

#for face and eye detection
while True:
    ret,frame=cap.read()
    if ret==False:
        break
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    faces=face_cascade.detectMultiScale(gray,1.1,8)
    cv2.imshow("gray",gray)
    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,100,0),4)
        roi_gray=gray[y:y+h,x:x+w]
        roi_color=frame[y:y+h,x:x+w]
        eyes=eye_cascade.detectMultiScale(roi_gray,1.1,28)
        if len(eyes)>0:
            cv2.putText(frame,"Eyes Detected",(x,y-20),cv2.FONT_HERSHEY_COMPLEX,0.7,(0,255,0),2)
        for (ex,ey,ew,eh) in eyes:
            cv2.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(0,255,0),4)
        smiles=smile_cascade.detectMultiScale(roi_gray,1.5,28)
        if len(smiles)>0:
            cv2.putText(frame,"Smiling",(x,y+h+30),cv2.FONT_HERSHEY_COMPLEX,0.7,(0,0,255),2)
        for (sx,sy,sw,sh) in smiles:
            cv2.rectangle(roi_color,(sx,sy),(sx+sw,sy+sh),(0,0,255),4)

    cv2.imshow("webcam face detection",frame)
    time.sleep(0.01) 
    if cv2.waitKey(1)&0xff==ord('q'):
        break
cap.release()
cv2.destroyAllWindows()