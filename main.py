import cv2
import mediapipe as mp
import pyautogui

pyautogui.FAILSAFE=False
screen_w,screen_h=pyautogui.size()

mp_face=mp.solutions.face_mesh
face=mp_face.FaceMesh(max_num_faces=1,refine_landmarks=True)

smooth_x,smooth_y=0,0
alpha=0.1

cap=cv2.VideoCapture(0)

RIGHT_IRIS=473
LEFT_IRIS=468

while True:
    success,frame=cap.read()
    frame=cv2.flip(frame,1)
    h,w,_=frame.shape

    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    result=face.process(rgb)

    if result.multi_face_landmarks:
        mesh=result.multi_face_landmarks[0].landmark

        # Iris positions
        right_iris_x=int(mesh[RIGHT_IRIS].x*w)
        right_iris_y=int(mesh[RIGHT_IRIS].y*h)

        cv2.circle(frame,(right_iris_x,right_iris_y),3,(0,255,0),-1)

        mouse_x=(right_iris_x/w)*screen_w
        mouse_y=(right_iris_y/h)*screen_h
        smooth_x=smooth_x+alpha*(mouse_x-smooth_x)
        smooth_y=smooth_y+alpha*(mouse_y-smooth_y)
        pyautogui.moveTo(smooth_x,smooth_y)

        # Blink detection using eye height
        left_top=mesh[159]
        left_bottom=mesh[145]
        blink_distance=abs(left_top.y-left_bottom.y)

        if blink_distance<0.01:
            pyautogui.click()
            cv2.putText(frame,"Clicked",(50,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

    cv2.imshow("Mouse movement using Eyes",frame)
    if cv2.waitKey(1)& 0XFF==ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

