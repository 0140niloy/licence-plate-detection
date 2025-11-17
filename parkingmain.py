import pigpio
import time
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from os.path import dirname, join
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
from imutils.video import VideoStream
import tensorflow as tf
import numpy as np
import imutils
import cv2
import os
import openpyxl
from openpyxl import Workbook
from openpyxl.utils import get_column_letter
from datetime import datetime

# Create a new workbook and worksheet
current_time = datetime.now()
filename = "parking_data" + current_time.strftime("%Y-%m-%d_%H-%M-%S") + ".xlsx"
wb = Workbook()
ws = wb.active

# Set the column headers
ws['A1'] = 'Date'
ws['B1'] = 'Time'
ws['C1'] = 'Occupancy'
ws['D1'] = 'Confidence'

# Initialize pigpio
pi = pigpio.pi()

# Constants
SERVO_PIN = 17  # GPIO pin connected to the servo
SERVO_CENTER = 1500  # Pulse width for center position
SERVO_FREE = 1500  # Pulse width for free position (90 degrees)
SERVO_FULL = 2000  # Pulse width for full position (180 degrees)
SERVO_ROTATE_TIME = 2  # Time in seconds to rotate the servo

# Set the initial servo position to center
pi.set_servo_pulsewidth(SERVO_PIN, SERVO_CENTER)

def draw_bounding_box(frame, occupancy, conf, x, y, w, h):
    if occupancy == "Parked":
        color = (0, 0, 255)
        text = "Parked"
        confidence = " ".format(conf)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.putText(frame, confidence, (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        # Add the data to the Excel sheet
        row = (datetime.now().strftime("%Y-%m-%d"), datetime.now().strftime("%H:%M:%S"), occupancy, conf)
        ws.append(row)
    elif occupancy == "Empty":
        color = (0, 255, 0)
        text = "Empty"
        confidence = " ".format(conf)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.putText(frame, confidence, (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        # Add the data to the Excel sheet
        row = (datetime.now().strftime("%Y-%m-%d"), datetime.now().strftime("%H:%M:%S"), occupancy, conf)
        ws.append(row)

def detect_and_predict_occupancy(frame, interpreter, x, y, w, h):
    # Preprocess the input frame
    blob = cv2.resize(frame, (224, 224))
    blob = img_to_array(blob)
    blob = preprocess_input(blob)
    blob = np.expand_dims(blob, axis=0)

    # Convert the input frame to FLOAT32
    # frame = frame.astype(np.float32)

    # Preprocess the input frame
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    interpreter.set_tensor(input_details['index'], blob)

    # Make predictions on the preprocessed frame
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details['index'])

    # Extract the predicted occupancy and confidence
    occupancy = ""
    conf = predictions[0][0]
    idx = np.argmax(predictions[0])
    if idx == 0:
        occupancy = "Empty"
    elif idx == 1:
        occupancy = "Parked"

    draw_bounding_box(frame, occupancy, conf, x, y, w, h)
    return (occupancy, conf)

# Load the TensorFlow Lite model
model_file = "parking_space_occupancy_detection.tflite"
interpreter = tf.lite.Interpreter(model_path=model_file)
interpreter.allocate_tensors()

# Initialize the video stream
print("Starting the CAMERA...")
vs = VideoStream(src=0).start()
time.sleep(2.0)

# Set the bounding box for parking space
x, y, w, h = (70, 70, 300, 200)

while True:
    frame = vs.read()
    frame = imutils.resize(frame, width=400)
    occupancy, conf = detect_and_predict_occupancy(frame, interpreter, x, y, w, h)
    if occupancy == "Parked":
        print("The parking space is occupied.")
    else:
        print("The parking space is free. Opening the gate...")
        # Rotate the servo motor to free position (90 degrees)
        pi.set_servo_pulsewidth(SERVO_PIN, SERVO_FREE)
        time.sleep(SERVO_ROTATE_TIME)
        # Return the servo motor to center position
        pi.set_servo_pulsewidth(SERVO_PIN, SERVO_CENTER)
    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

# Save the Excel sheet
wb.save(filename)

# Stop pigpio and cleanup
pi.stop()
cv2.destroyAllWindows()
vs.top()

