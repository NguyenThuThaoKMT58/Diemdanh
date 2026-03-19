import cv2
from datetime import datetime

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

faceCascade = cv2.CascadeClassifier(
cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

names = ['None','Thao','Kim']

cam = cv2.VideoCapture(0)

font = cv2.FONT_HERSHEY_SIMPLEX

while True:

    ret, img = cam.read()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(gray,1.2,5)

    for(x,y,w,h) in faces:

        cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)

        id, confidence = recognizer.predict(gray[y:y+h,x:x+w])

        if confidence < 70:

            name = names[id]

            now = datetime.now()

            time = now.strftime("%H:%M:%S")
            date = now.strftime("%d/%m/%Y")

            with open("attendance.csv","a") as f:
                f.write(f"{name},{time},{date}\n")

        else:
            name = "Unknown"

        cv2.putText(img,str(name),(x,y-5),
                    font,1,(255,255,255),2)

    cv2.imshow('Face Attendance',img)

    if cv2.waitKey(10) & 0xff == 27:
        break

cam.release()
cv2.destroyAllWindows()