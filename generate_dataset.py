import cv2
import numpy as np
import os
import random
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_SIG = os.path.join(SCRIPT_DIR, "ref_signature.png")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "signature_data")

IMG_SIZE = (105, 105)
COUNT_PER_CLASS = 100

def create_dirs():
    for category in ["authentic", "forged"]:
        path = os.path.join(OUTPUT_DIR, category)
        os.makedirs(path, exist_ok=True)

def augment_image(image):
    rows, cols = image.shape[:2]
    
    angle = random.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
    img_rot = cv2.warpAffine(image, M, (cols, rows), borderValue=(255,255,255))
    
    scale = random.uniform(0.9, 1.1)
    resize_h, resize_w = int(rows * scale), int(cols * scale)
    img_scale = cv2.resize(img_rot, (resize_w, resize_h))
    
    if scale > 1:
        y = (resize_h - rows) // 2
        x = (resize_w - cols) // 2
        img_final = img_scale[y:y+rows, x:x+cols]
    else:
        pad_y = (rows - resize_h) // 2
        pad_x = (cols - resize_w) // 2
        img_final = cv2.copyMakeBorder(img_scale, pad_y, rows-resize_h-pad_y, 
                                     pad_x, cols-resize_w-pad_x, 
                                     cv2.BORDER_CONSTANT, value=[255,255,255])

    noise = np.random.normal(0, 5, img_final.shape).astype(np.uint8)
    img_final = cv2.add(img_final, noise)
    
    return cv2.resize(img_final, IMG_SIZE)

def generate_synthetic_forgery(index):
    img = Image.new('RGB', (200, 100), color=(255, 255, 255))
    d = ImageDraw.Draw(img)
    
    if random.random() > 0.5:
        fake_names = ["Not John", "Fake Sign", "Urgent", "Void", "X", "Dr. Unknown"]
        text = random.choice(fake_names)
        try:
            font = ImageFont.load_default() 
        except:
            font = None
        
        d.text((random.randint(10, 50), random.randint(10, 50)), text, fill=(0,0,0))
    
    else:
        for _ in range(random.randint(3, 8)):
            x1, y1 = random.randint(0, 200), random.randint(0, 100)
            x2, y2 = random.randint(0, 200), random.randint(0, 100)
            d.line([(x1,y1), (x2,y2)], fill=(0,0,0), width=random.randint(1, 3))

    open_cv_image = np.array(img)
    open_cv_image = open_cv_image[:, :, ::-1].copy()
    return cv2.resize(open_cv_image, IMG_SIZE)

def main():
    if not os.path.exists(SOURCE_SIG):
        print(f"Error: '{SOURCE_SIG}' not found. Please ensure the reference signature exists.")
        return

    print("Initializing Dataset Generation...")
    create_dirs()
    
    original = cv2.imread(SOURCE_SIG)
    
    print(f"Generating {COUNT_PER_CLASS} Authentic samples...")
    for i in range(COUNT_PER_CLASS):
        aug_img = augment_image(original)
        path = f"{OUTPUT_DIR}/authentic/auth_{i:04d}.png"
        cv2.imwrite(path, aug_img)
        
    print(f"Generating {COUNT_PER_CLASS} Forged samples...")
    for i in range(COUNT_PER_CLASS):
        forg_img = generate_synthetic_forgery(i)
        path = f"{OUTPUT_DIR}/forged/forg_{i:04d}.png"
        cv2.imwrite(path, forg_img)

    print(f"\nDataset created at: {os.path.abspath(OUTPUT_DIR)}")
    print("Structure:")
    print(f"  - {OUTPUT_DIR}/authentic/ (Positive Class)")
    print(f"  - {OUTPUT_DIR}/forged/    (Negative Class)")

if __name__ == "__main__":
    main()