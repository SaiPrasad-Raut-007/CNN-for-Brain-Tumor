import cv2 as cv
import os
import numpy as np

def imgPreprocessing(image_path, save_path):
    image = cv.imread(image_path)
    if image is None:
        return

    image_u8 = image.astype(np.uint8)
    gray = cv.cvtColor(image_u8, cv.COLOR_RGB2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)

    ret, thresh = cv.threshold(blur, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    thresh = cv.erode(thresh, kernel, iterations=2)
    thresh = cv.dilate(thresh, kernel, iterations=2)

    cnts, heir = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    if not cnts:
        resized = cv.resize(image_u8, (224, 224))
        cv.imwrite(save_path, resized)
        return

    c = max(cnts, key=cv.contourArea)
    x, y, w, h = cv.boundingRect(c)

    cropped = image_u8[y : y + h, x : x + w]
    resized = cv.resize(cropped, (224, 224))

    cv.imwrite(save_path, resized)

# input_dir = "./Training"
input_dir = "./Testing"
# output_dir = "./Processed_Training"
output_dir = "./Processed_Test"
classes = ["glioma", "meningioma", "notumor", "pituitary"]

for cls in classes:
    print(f"Processing {cls}...")

    class_input_dir = os.path.join(input_dir, cls)
    class_output_dir = os.path.join(output_dir, cls)

    os.makedirs(class_output_dir, exist_ok=True)

    for filename in os.listdir(class_input_dir):
        img_path = os.path.join(class_input_dir, filename)

        if os.path.isfile(img_path):
            save_path = os.path.join(class_output_dir, filename)
            imgPreprocessing(img_path, save_path)

print("Preprocessing complete! All images saved to:", output_dir)
