import os
from pathlib import Path
import cv2
import pytesseract
import fitz  # PyMuPDF
from PIL import Image
import numpy as np

# Preprocess Image for better text
def preprocess_image(path):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Noise removal
    gray = cv2.fastNlMeansDenoising(gray, h=10)

    # Threshold (makes text sharp)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 35, 11
    )
    return thresh

# Extract text from image
def extract_from_image(path):
    processed = preprocess_image(path)
    text = pytesseract.image_to_string(processed, lang="eng")
    return text

# Extract text from PDF
def extract_from_pdf(path):
    text = ""
    doc = fitz.open(path)
    for page in doc:
        text += page.get_text()
    return text

# Save as TXT
def save_text(path, text):
    out_folder = "extracted_text"
    Path(out_folder).mkdir(exist_ok=True)
    filename = Path(path).stem + ".txt"
    outpath = os.path.join(out_folder, filename)

    with open(outpath, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"✅ Saved to: {outpath}")

# Process all files in /input folder
def main():
    input_dir = "input"
    Path(input_dir).mkdir(exist_ok=True)

    files = list(Path(input_dir).glob("*"))
    if not files:
        print("📂 Put files inside 'input' folder first!")
        return

    print("⏳ Extracting text...")

    for f in files:
        f = str(f)
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            text = extract_from_image(f)
        elif f.lower().endswith(".pdf"):
            text = extract_from_pdf(f)
        else:
            print(f"⚠ Skipped unsupported file: {f}")
            continue

        save_text(f, text)

    print("\n🎉 Done! All text saved in 'extracted_text' folder.")

if __name__ == "__main__":
    main()
