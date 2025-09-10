import cv2
import numpy as np
import time

print("Starting Magical Cloak... Get ready with your cloth!")

# Step 1: Open webcam
cap = cv2.VideoCapture(0)

# Step 2: Warm up camera
time.sleep(3)

background = 0
for i in range(30):  # Capture background frames
    ret, background = cap.read()
background = np.flip(background, axis=1)

# Step 3: Main loop
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = np.flip(frame, axis=1)

    # Convert to HSV color space
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 🎨 Detect white cloak (high brightness, low saturation)
    lower_white = np.array([0, 0, 200])    # Lower bound
    upper_white = np.array([180, 30, 255]) # Upper bound
    mask = cv2.inRange(hsv, lower_white, upper_white)

    # Remove noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    mask = cv2.dilate(mask, np.ones((3,3), np.uint8), iterations=1)

    # Inverse mask
    mask_inv = cv2.bitwise_not(mask)

    # Cloak area → replace with background
    cloak_area = cv2.bitwise_and(background, background, mask=mask)

    # Non-cloak area → keep from current frame
    non_cloak_area = cv2.bitwise_and(frame, frame, mask=mask_inv)

    # Final output
    final_output = cv2.addWeighted(cloak_area, 1, non_cloak_area, 1, 0)

    cv2.imshow("Magical Cloak (White Edition)", final_output)

    # Press 'q' to quit
    if cv2.waitKey(1) == ord('q'):
        break
