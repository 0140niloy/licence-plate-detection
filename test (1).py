import cv2
import numpy as np
import os
import pytesseract
import threading
import time
from colorama import Fore, Style

frameWidth = 640    # Frame Width
frameHeight = 480   # Frame Height
plateCascade = cv2.CascadeClassifier(r"/home/niloy/Videos/ocr/num/licence_plate.xml")
minArea = 500
save_path = r"/home/niloy/Videos/ocr/num/license_plate"
extracted_text = ""

# Set the path to the Tesseract executable (update this based on your system configuration)
pytesseract.pytesseract.tesseract_cmd = r'/usr/bin/tesseract'

# Function to perform OCR on an image
def recognize_text(image):
    global extracted_text
    # Preprocess the image (if required)
    # image = preprocess_image(image)

    # Perform OCR using pytesseract
    text = pytesseract.image_to_string(image)
    extracted_text = text.strip()
    print("Extracted Text:", extracted_text)

def process_frame(frame):
    global extracted_text
    img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    numberPlates = plateCascade.detectMultiScale(img_gray, 1.1, 4)

    for (x, y, w, h) in numberPlates:
        area = w * h
        if area > minArea:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, "NumberPlate", (x, y - 5), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)
            imgRoi = frame[y:y + h, x:x + w]
            cv2.imshow("ROI", imgRoi)
            # Save the captured image
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            cv2.imwrite(os.path.join(save_path, "number_plate.jpg"), imgRoi)
            # Perform text recognition in the main thread
            recognize_text(imgRoi)
            
            # Check if the extracted number is 322000
            if extracted_text == "322000":
                print(Fore.RED + "Access Denied" + Style.RESET_ALL)
                # Save the extracted text
                with open(os.path.join(save_path, "access_denied.txt"), "w") as file:
                    file.write(extracted_text)
                return

    cv2.imshow("Result", frame)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, frameWidth)
    cap.set(4, frameHeight)
    cap.set(10, 150)
    count = 0
    timer_started = False
    timer_duration = 15  # seconds
    start_time = 0

    while True:
        success, img = cap.read()

        if timer_started and (cv2.waitKey(1) & 0xFF == ord('s') or time.time() - start_time >= timer_duration):
            break

        if success:
            process_frame(img)

            if not timer_started:
                timer_started = True
                start_time = time.time()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

