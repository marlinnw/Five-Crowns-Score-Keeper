"""
YOLOv8 Logo Tracking System using Arduino - Python Code

This script loads the trained NMSU logo model (best.pt) and uses the center
of the detected logo to send coordinate commands to an Arduino-controlled
webcam mount, keeping the logo centered in the frame.
"""
import numpy as np
import serial
import time
import sys
import cv2
from ultralytics import YOLO
import pygame

SONG_FILE = 'Fight_Song.mp3' 
CENTERED_TOLERANCE = 50   
is_playing = False

# --- CONFIGURATION ---
# Instantiate the audio player
pygame.mixer.init()


# 1. PATH TO THE TRAINED YOLO MODEL
MODEL_WEIGHTS_PATH = 'Model_training/logo_detection/nmsu_logo_run8/weights/best.pt' 

# 2. SERIAL PORT SETUP 
SERIAL_PORT = '/dev/cu.usbmodem1101'
BAUD_RATE = 9600

# 3. INFERENCE THRESHOLDS
#  MUST HAVE A CONFIDENCE LEVEL OF 50 OR GREATER TO RETURN AS A DETECTION 
CONFIDENCE_THRESHOLD = 0.50 
# INTERSECTION OVER UNION (TO HELP MINIMIZE FALSE POSITIVE DETECTIONS)
IOU_THRESHOLD = 0.20 

# --- INITIALIZATION ---

# 1. Arduino Serial Connection
try:
    arduino = serial.Serial('/dev/cu.usbmodem101', 9600)
    time.sleep(2) 
    print(f"Connection to Arduino established on {SERIAL_PORT}...")
except serial.SerialException as e:
    print(f"Error opening serial port: {e}")
    print("Please check the port name and ensure the Arduino is connected.")
    sys.exit(1)

# 2. YOLO MODEL LOADING
try:
    model = YOLO(MODEL_WEIGHTS_PATH)
    print(f"YOLOv8 Model loaded from: {MODEL_WEIGHTS_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Ensure the MODEL_WEIGHTS_PATH is correct and the file exists.")
    sys.exit(1)

# 3. Video Capture Setup
cap = cv2.VideoCapture(0)

# --- DYNAMIC RESOLUTION DETECTION & CENTER CALCULATION ---
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# DETERMINE THE CENTER OF THE SCREEN
CENTER_X = w // 2
CENTER_Y = h // 2

# TERMINAL COMMUNICATION TO DISPLAY DETECTED RESOLUTION
print(f"\nDetected Camera Resolution: {w}x{h}")
print(f"Tracking Center Point: ({CENTER_X}, {CENTER_Y})")
print("------------------------------------------")

# Main loop
while True:
    ret, img = cap.read()
    
    if not ret:
        print("Error reading frame from camera.")
        break

    # Flip the image horizontally for natural webcam feel (optional)
    img = cv2.flip(img, 1)

    # --- YOLOv8 DETECTION ---
    # Perform inference using the specified thresholds
    results = model.predict(
        source=img,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        verbose=False
    )
    
    # Check if any objects were detected
    detections = results[0].boxes.data

    # --- TRACKING LOGIC ---
    if len(detections) > 0:
        # Only track the first (highest confidence) detected logo
        detection = detections[0]
        
        # Bounding box coordinates (x1, y1, x2, y2)
        x1, y1, x2, y2 = map(int, detection[:4])
        
        # Calculate the center point of the detected logo
        logo_center_x = x1 + (x2 - x1) // 2 
        logo_center_y = y1 + (y2 - y1) // 2 

        # Calculate logo center from screen center
        distance = np.sqrt((logo_center_x - CENTER_X)**2 + (logo_center_y - CENTER_Y)**2)

        if distance < CENTERED_TOLERANCE:
            cv2.rectangle(img, (x1, y1), (x2, y2), (140, 10, 66), 2)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if distance < CENTERED_TOLERANCE and not is_playing:
            # Logo is centered enough and song is not playing, so start it
            try:
                pygame.mixer.music.load(SONG_FILE)
                pygame.mixer.music.play(-1) # Loop indefinitely
                is_playing = True
            except pygame.error as e:
                print(f"Error loading or playing song: {e}")
                
        elif distance >= CENTERED_TOLERANCE and is_playing:
            # Logo is no longer centered and song is playing, so stop it
            pygame.mixer.music.stop()
            is_playing = False

        # --- SERIAL DATA TRANSMISSION ---
        # Data format: X[x\_coord]Y[y\_coord]Z 
        data = "X{0:d}Y{1:d}Z".format(logo_center_x, logo_center_y)
        print (f"output = '{data}' (Logo Center: {logo_center_x}, {logo_center_y})")

        arduino.write(data.encode('ascii'))
        
        cv2.circle(img, (logo_center_x, logo_center_y), 5, (0, 0, 255), -1)

    # If no detections, stop the servos and stop playing the fight song if it is playing
    else:
        data = "X960Y540Z"
        arduino.write(data.encode('ascii'))
        pygame.mixer.music.stop()
        pass


    # --- VISUAL FEEDBACK (Crosshair) ---
    # Horizontal line
    cv2.line(img, (w, CENTER_Y), (0, CENTER_Y), (0, 255, 255), 1)
    # Vertical line
    cv2.line(img, (CENTER_X, 0), (CENTER_X, h), (0, 255, 255), 1)
    # Center circle
    cv2.circle(img, (CENTER_X, CENTER_Y), 5, (255, 255, 255), -1)

    cv2.imshow('NMSU Logo Tracker', img)

    # --- EXIT CONDITION ---
    k = cv2.waitKey(1) & 0xff
    if k == 27: # ESC key
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
#arduino.close()