import cv2
import os
output_dir="./data"
os.makedirs(output_dir,exist_ok=True)
cam=cv2.VideoCapture(0)

name= input("Enter the label for your image ")
output_path=os.path.join(output_dir,name)
os.makedirs(output_path,exist_ok=True)

extract_dirs=os.listdir(output_path)
kun=len(extract_dirs)
while True:
    ret,frames=cam.read()
    if not ret:
        break
    cv2.imshow("Capturing.......",frames)
    if cv2.waitKey(1)& 0xFF== ord("s"):
       kun+=1
       image_path=os.path.join(output_path,f"{name}_{kun}.jpg")
       cv2.imwrite(image_path,frames)
       print(f"image saved {image_path}")
    elif cv2.waitKey(1) & 0xFF==ord("q"):
        break
cam.release()
cv2.destroyAllWindows()