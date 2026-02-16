from PIL import Image
from pytesseract import pytesseract
import pandas as pd


class TesseractOCR:

    def __init__(self, tesseract_path: str = r'C:\Program Files\Tesseract-OCR\tesseract.exe'):
        pytesseract.tesseract_cmd = tesseract_path

    def ocr_to_json(self, image_path: str) -> dict:
        image = Image.open(image_path)
        text = pytesseract.image_to_string(image, lang="por")

        return {
            "image": image_path,
            "text": text.strip(),
        }

    def ocr_with_confidence(self, image_path: str) -> dict:
        image = Image.open(image_path)
        data = pytesseract.image_to_data(
            image, lang="por", output_type=pytesseract.Output.DICT)

        words_data = []
        n_boxes = len(data['text'])

        for i in range(n_boxes):
            if int(data['conf'][i]) > 0:
                word_info = {
                    'text': data['text'][i],
                    'confidence': float(data['conf'][i])
                }
                words_data.append(word_info)

        return {
            "image": image_path,
            "words": words_data
        }
