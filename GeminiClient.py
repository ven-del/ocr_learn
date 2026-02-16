import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types


class GeminiClient:

    def __init__(self):
        load_dotenv()
        self.client = genai.Client()

    def improve_low_confidence_words(self, ocr_data: dict, threshold: float = 70.0) -> dict:
        low_confidence_words = [
            word for word in ocr_data.get('words', [])
            if word['confidence'] < threshold
        ]

        if not low_confidence_words:
            return {
                "status": "no_corrections_needed",
                "original_data": ocr_data,
                "corrections": []
            }

        corrections = []
        for word_data in low_confidence_words:
            improved_word = self._get_improved_word(word_data)
            corrections.append({
                "original": word_data['text'],
                "original_confidence": word_data['confidence'],
                "suggested": improved_word
            })

        return {
            "status": "corrections_made",
            "image": ocr_data.get('image'),
            "corrections": corrections,
            "total_words": len(ocr_data.get('words', [])),
            "low_confidence_count": len(low_confidence_words)
        }

    def _get_improved_word(self, word_data: dict) -> str:
        prompt = f"""Analise a palavra extraida por OCR: "{word_data['text']}"
Confianca do OCR: {word_data['confidence']:.2f}%

Com base no contexto de reconhecimento de texto em portugues, qual e a palavra mais provavel que deveria estar escrita? 
Responda APENAS com a palavra corrigida, sem explicacoes ou pontuacao adicional."""

        try:
            response = self.client.generate_content(
                model='gemini-2.5-flash', contents=prompt, 
                config=types.GenerateContentConfig(
                    temperature=0.2
                )
                )
            suggested_word = response.text.strip()
            return suggested_word
        except Exception as e:
            return word_data['text'].lower()
