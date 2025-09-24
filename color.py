import cv2
import numpy as np
import time

print("Starting Skin Invisibility Effect...")
print("-> Please move out of the frame so I can capture the background.")
print("-> Capturing in 3...")
time.sleep(1)
print("-> 2...")
time.sleep(1)
print("-> 1...")
time.sleep(1)

cap = cv2.VideoCapture(0)


time.sleep(3)

# Capture a single frame for the background
for i in range(60):
    ret, background = cap.read()

# Flip the background so it's not mirrored
background = np.flip(background, axis=1)

print("-> Background captured! You can now show your hands/face to the camera.")

# --- Main Loop ---
while(cap.isOpened()):
    ret, img = cap.read()
    if not ret:
        break

    # Flip the current frame
    img = np.flip(img, axis=1)

    # Convert the frame to the YCrCb color space, which is better for skin detection
    ycrcb_img = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)

    # Define the lower and upper bounds for skin color in YCrCb
    # These values are generally effective across different skin tones
    lower_range = np.array([0, 133, 77])
    upper_range = np.array([255, 173, 127])
    
    # Create the mask to detect skin
    mask = cv2.inRange(ycrcb_img, lower_range, upper_range)

    # Refine the mask to remove noise and improve detection
    # This helps in removing small false positive pixels
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8), iterations=1)

    # Create an inverse mask to select everything BUT the skin
    mask_inverse = cv2.bitwise_not(mask)

    # Isolate the part of the image that is NOT skin
    img_without_skin = cv2.bitwise_and(img, img, mask=mask_inverse)

    # Isolate the part of the BACKGROUND that corresponds to the skin's position
    background_for_skin = cv2.bitwise_and(background, background, mask=mask)

    # Combine the two parts to create the final image
    final_output = cv2.addWeighted(img_without_skin, 1, background_for_skin, 1, 0)

    # Display the final output
    cv2.imshow("Skin Invisibility", final_output)

    # Exit the loop if the 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()