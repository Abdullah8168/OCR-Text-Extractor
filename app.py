from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pytesseract
import cv2
import numpy as np
from PIL import Image
import base64
import os
import time
import re

app = Flask(__name__)
CORS(app)

pytesseract.pytesseract.tesseract_cmd = \
    r'C:\Program Files\Tesseract-OCR\tesseract.exe'

LANGUAGES = {
    'English':            'eng',
    'Arabic':             'ara',
    'Urdu':               'urd',
    'French':             'fra',
    'German':             'deu',
    'Spanish':            'spa',
    'Chinese Simplified': 'chi_sim',
    'Hindi':              'hin',
    'Auto Detect':        'eng+ara+urd+fra+deu+spa'
}

# ── Preprocessing ─────────────────────────────────────
def preprocess_image(img):
    gray       = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised   = cv2.fastNlMeansDenoising(gray, h=10)
    clahe      = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrasted = clahe.apply(denoised)
    _, thresh  = cv2.threshold(contrasted, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh

def preprocess_aggressive(img):
    """Stronger preprocessing for difficult images"""
    gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Upscale small images for better OCR
    h, w      = gray.shape
    if w < 1000:
        scale = 2.0
        gray  = cv2.resize(gray, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_CUBIC)
    # Stronger denoise
    denoised  = cv2.fastNlMeansDenoising(gray, h=15)
    # Sharpen
    kernel    = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(denoised, -1, kernel)
    # CLAHE
    clahe     = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contrasted = clahe.apply(sharpened)
    # Otsu threshold
    _, thresh = cv2.threshold(contrasted, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh

# ── Text Refinement ───────────────────────────────────
def refine_text(text, lang_code):
    if not text:
        return text

    # Fix common OCR character confusions
    replacements = {
        # Numbers mistaken for letters
        '|':  'I',
        '!':  'I',
        '0':  'O',  # only in all-letter context (handled below)
        # Common OCR artifacts
        ',,': '"',
        "''": '"',
        '``': '"',
        '…':  '...',
    }

    refined = text

    # Remove non-printable / garbage characters
    refined = re.sub(r'[^\x20-\x7E\u0600-\u06FF\u0900-\u097F\n\r\t]',
                     '', refined)

    # Fix multiple spaces
    refined = re.sub(r'[ \t]+', ' ', refined)

    # Fix multiple blank lines
    refined = re.sub(r'\n{3,}', '\n\n', refined)

    # Remove lines that are just symbols/garbage (less than 2 real chars)
    lines   = refined.splitlines()
    cleaned = []
    for line in lines:
        letters = re.sub(r'[^a-zA-Z0-9\u0600-\u06FF\u0900-\u097F]', '', line)
        if len(letters) >= 2 or line.strip() == '':
            cleaned.append(line)
    refined = '\n'.join(cleaned)

    # Fix broken words (hyphen at end of line)
    refined = re.sub(r'-\n(\w)', r'\1', refined)

    # Strip leading/trailing whitespace per line
    refined = '\n'.join(line.strip() for line in refined.splitlines())

    # Final strip
    refined = refined.strip()

    return refined

# ── Confidence / Accuracy Score ───────────────────────
def get_confidence_score(img, lang_code):
    """
    Uses Tesseract's built-in confidence per word.
    Returns average confidence across all detected words.
    """
    try:
        processed = preprocess_image(img)
        pil_img   = Image.fromarray(processed)
        data      = pytesseract.image_to_data(
            pil_img,
            lang=lang_code,
            config='--oem 3 --psm 6',
            output_type=pytesseract.Output.DICT
        )
        confidences = [
            int(c) for c in data['conf']
            if str(c).strip() != '-1' and int(c) >= 0
        ]
        if not confidences:
            return 0, 0, 0
        avg_conf  = round(sum(confidences) / len(confidences), 1)
        high_conf = sum(1 for c in confidences if c >= 70)
        low_conf  = sum(1 for c in confidences if c < 70)
        return avg_conf, high_conf, low_conf
    except Exception:
        return 0, 0, 0

def calculate_text_quality(raw_text, refined_text):
    """
    Estimates text quality based on:
    - Ratio of real words vs garbage
    - Presence of proper spacing
    - Character noise ratio
    """
    if not raw_text:
        return 0

    total_chars  = len(raw_text)
    clean_chars  = len(re.sub(r'[^a-zA-Z0-9\u0600-\u06FF\u0900-\u097F\s]',
                               '', raw_text))
    noise_ratio  = 1 - (clean_chars / total_chars) if total_chars > 0 else 1

    words        = raw_text.split()
    real_words   = [w for w in words
                    if re.search(r'[a-zA-Z\u0600-\u06FF\u0900-\u097F]{2,}', w)]
    word_ratio   = len(real_words) / len(words) if words else 0

    quality      = round((word_ratio * 0.6 + (1 - noise_ratio) * 0.4) * 100, 1)
    return min(quality, 100.0)

# ── Multi-pass OCR ────────────────────────────────────
def run_ocr_multipass(img, lang_code):
    """
    Runs OCR with multiple preprocessing strategies,
    picks the best result based on confidence.
    """
    results = []

    # Pass 1: Standard preprocessing
    try:
        processed1 = preprocess_image(img)
        pil1       = Image.fromarray(processed1)
        text1      = pytesseract.image_to_string(
            pil1, lang=lang_code, config='--oem 3 --psm 6').strip()
        conf1, h1, l1 = get_confidence_score(img, lang_code)
        results.append((text1, conf1, processed1))
    except Exception:
        pass

    # Pass 2: Aggressive preprocessing
    try:
        processed2 = preprocess_aggressive(img)
        pil2       = Image.fromarray(processed2)
        text2      = pytesseract.image_to_string(
            pil2, lang=lang_code, config='--oem 3 --psm 6').strip()
        conf2, h2, l2 = get_confidence_score(img, lang_code)
        results.append((text2, conf2, processed2))
    except Exception:
        pass

    # Pass 3: Different PSM mode (for single column text)
    try:
        processed3 = preprocess_image(img)
        pil3       = Image.fromarray(processed3)
        text3      = pytesseract.image_to_string(
            pil3, lang=lang_code, config='--oem 3 --psm 4').strip()
        conf3, h3, l3 = get_confidence_score(img, lang_code)
        results.append((text3, conf3, processed3))
    except Exception:
        pass

    if not results:
        return '', 0, None

    # Pick result with highest confidence
    best = max(results, key=lambda x: x[1])
    return best[0], best[1], best[2]

# ── Main Extract Function ─────────────────────────────
def extract_text(img, lang_code, preprocess=True):
    start = time.time()

    # Run multi-pass OCR
    raw_text, ocr_confidence, best_processed = run_ocr_multipass(img, lang_code)

    # Refine the text
    refined_text = refine_text(raw_text, lang_code)

    duration = round(time.time() - start, 2)

    # Stats
    words    = [w for w in refined_text.split() if w.strip()]
    lines    = [l for l in refined_text.splitlines() if l.strip()]
    chars    = len(refined_text.replace('\n', '').replace(' ', ''))
    h, w     = img.shape[:2]

    # Quality scores
    text_quality    = calculate_text_quality(raw_text, refined_text)
    overall_score   = round((ocr_confidence * 0.6 + text_quality * 0.4), 1)

    # Determine quality label
    if overall_score >= 80:
        quality_label = 'Excellent'
        quality_color = 'green'
    elif overall_score >= 60:
        quality_label = 'Good'
        quality_color = 'blue'
    elif overall_score >= 40:
        quality_label = 'Fair'
        quality_color = 'orange'
    else:
        quality_label = 'Poor'
        quality_color = 'red'

    stats = {
        'word_count':       len(words),
        'line_count':       len(lines),
        'char_count':       chars,
        'processing_time':  duration,
        'image_width':      w,
        'image_height':     h,
        'language':         lang_code,
        'ocr_confidence':   ocr_confidence,
        'text_quality':     text_quality,
        'overall_score':    overall_score,
        'quality_label':    quality_label,
        'quality_color':    quality_color,
    }
    return refined_text, raw_text, stats, best_processed

# ── Routes ────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/extract', methods=['POST'])
def extract():
    try:
        file       = request.files.get('image')
        language   = request.form.get('language', 'English')
        preprocess = request.form.get('preprocess', 'true') == 'true'

        if not file:
            return jsonify({'success': False, 'message': '❌ No image uploaded!'})

        img_bytes = file.read()
        img_array = np.frombuffer(img_bytes, np.uint8)
        img       = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'success': False, 'message': '❌ Invalid image!'})

        lang_code = LANGUAGES.get(language, 'eng')
        refined_text, raw_text, stats, best_processed = extract_text(
            img, lang_code, preprocess)

        if not refined_text and not raw_text:
            return jsonify({'success': False,
                            'message': '❌ No text found in image!'})

        # Encode processed image
        preview_b64 = ''
        if best_processed is not None:
            _, buf      = cv2.imencode('.jpg', best_processed)
            preview_b64 = 'data:image/jpeg;base64,' + \
                          base64.b64encode(buf).decode()

        return jsonify({
            'success':      True,
            'text':         refined_text,
            'raw_text':     raw_text,
            'stats':        stats,
            'preview':      preview_b64
        })

    except Exception as e:
        return jsonify({'success': False, 'message': f'❌ Error: {str(e)}'})

@app.route('/languages')
def get_languages():
    return jsonify({'languages': list(LANGUAGES.keys())})

if __name__ == '__main__':
    app.run(debug=True, port=5001)