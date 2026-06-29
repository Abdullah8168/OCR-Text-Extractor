# OCR Text Extractor 

A multi-language OCR system that extracts text from images using **Tesseract OCR**, **OpenCV**, and **Flask**.

---

## ✨ Features
- 🌐 9 languages including Arabic, Urdu, Hindi
- 🔧 Auto image preprocessing for better accuracy
- 🔁 Multi-pass OCR — picks best result from 3 strategies
- ✂️ Text refinement — removes garbage, fixes broken words
- 📊 Accuracy scoring with Excellent/Good/Fair/Poor rating
- 🔄 Raw vs Refined output comparison
- 💾 Download extracted text as `.txt`

---

## 🛠️ Tech Stack
| Tool | Purpose |
|---|---|
| Tesseract OCR | Core OCR engine |
| Pytesseract | Python wrapper |
| OpenCV | Image preprocessing |
| Flask | Web server |
| Pillow | Image handling |

---

## ⚙️ Installation

### 1. Install Tesseract
👉 [Download Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
- Check ✅ **Add to PATH** during install

### 2. Clone & Setup
```bash
git clone https://github.com/Abdullah8168/OCR-Text-Extractor.git
cd OCR-Text-Extractor
py -3.11 -m venv venv
venv\Scripts\activate
pip install flask flask-cors pytesseract opencv-python Pillow numpy
```

### 3. Run
```bash
python app.py
```
Open `http://localhost:5001`

---

## 🔄 How It Works
```
Upload Image → Preprocess → Multi-Pass OCR → Refine Text → Show Results
```

### Preprocessing
- Grayscale → Denoise → CLAHE Contrast → Otsu Threshold

### Multi-Pass OCR (3 strategies)
- Standard preprocessing + PSM 6
- Aggressive (2x upscale + sharpen) + PSM 6
- Standard preprocessing + PSM 3
- Best confidence score wins ✅

### Text Refinement
- Removes garbage characters
- Fixes hyphen-broken words
- Collapses blank lines

### Accuracy Score
- OCR confidence (Tesseract per-word scores)
- Text quality (real words vs garbage ratio)
- Combined into final % with label

---

## 🌐 Supported Languages
English, Arabic, Urdu, French, German, Spanish, Chinese, Hindi, Auto Detect

---

## 👨‍💻 Author
**Abdullah** — [@Abdullah8168](https://github.com/Abdullah8168)
