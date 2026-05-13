import cv2
import numpy as np
import easyocr
import imutils
import torch
import re

IMAGE_SIZE = (105, 105)

class ImagePreprocessor:
    @staticmethod
    def load_and_prep(image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Image not found: {image_path}")
        return img

    @staticmethod
    def deskew_image(image):
        # Corrects image orientation by finding the rotation angle of text
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.bitwise_not(gray)
        coords = np.column_stack(np.where(gray > 0))
        angle = cv2.minAreaRect(coords)[-1]
        
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
            
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, M, (h, w), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def preprocess_signature_inference(img_crop):
        img_crop = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
        img_crop = cv2.resize(img_crop, IMAGE_SIZE)
        img_crop = np.invert(img_crop)
        img_tensor = torch.from_numpy(img_crop).float() / 255.0
        return img_tensor.unsqueeze(0).unsqueeze(0)

class SignatureDetector:
    def extract_signature(self, image):
        # Heuristic to look for signatures in the bottom-right 40% of the cheque
        height, width = image.shape[:2]
        start_row, start_col = int(height * 0.60), int(width * 0.55)
        roi = image[start_row:height, start_col:width]
        
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 5)) 
        dilation = cv2.dilate(binary, kernel, iterations=2)
        
        cnts = cv2.findContours(dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = imutils.grab_contours(cnts)
        
        if not cnts: return None, None

        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        
        if w < 50 or h < 20: return None, None

        pad = 15
        sig_crop = roi[max(0, y-pad):min(roi.shape[0], y+h+pad), 
                       max(0, x-pad):min(roi.shape[1], x+w+pad)]
        
        return sig_crop, (start_col + x, start_row + y, w, h)

class ChequeOCR:
    def __init__(self):
        self.reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available(), verbose=False)

    def process_text(self, image):
        results = self.reader.readtext(image)
        extracted_text = " ".join([res[1] for res in results])
        
        return {
            "payer_name": self._heuristic_name(results),
            "date": self._extract_regex(r'\d{2}[/-]\d{2}[/-]\d{4}', extracted_text),
            "micr": self._extract_regex(r'[cCdD]\d{9}[cCdD]', extracted_text),
            "bank": self._heuristic_bank(extracted_text)
        }

    def _extract_regex(self, pattern, text):
        match = re.search(pattern, text)
        return match.group(0) if match else None

    def _heuristic_name(self, results):
        for (_, text, _) in results:
            if text.isupper() and len(text) > 5 and "BANK" not in text:
                return text
        return None
    
    def _heuristic_bank(self, text):
        banks = ["HDFC", "SBI", "CHASE", "BOA", "CITI"]
        for b in banks:
            if b in text.upper(): return b
        return "Unknown"