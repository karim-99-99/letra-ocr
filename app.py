from fastapi import FastAPI, File, UploadFile, HTTPException
from paddleocr import PaddleOCR
import uvicorn
import tempfile
import os
import traceback
import cv2
import numpy as np
from PIL import Image
from typing import Dict, List, Optional
import platform

app = FastAPI(title="OCR Service", version="1.0.0")

# Initialize PaddleOCR with Arabic and English support
# Lazy loading - model loads on first request
_ocr_model = None

def preprocess_image(image_path: str, light_preprocessing: bool = True) -> str:
    """
    Preprocess image to enhance OCR accuracy
    Light preprocessing: Just resize and slight contrast enhancement
    Full preprocessing: Includes denoising and binarization
    """
    # Normalize path for Windows compatibility
    normalized_path = os.path.normpath(image_path)
    if platform.system() == 'Windows':
        normalized_path = normalized_path.replace('/', '\\')
    
    # Read image
    img = cv2.imread(normalized_path)
    if img is None:
        raise ValueError(f"Failed to read image from path: {normalized_path}")
    
    # Get original dimensions
    height, width = img.shape[:2]
    print(f"Original image size: {width}x{height}")
    
    if light_preprocessing:
        # Light preprocessing - minimal changes
        print("Applying light preprocessing...")
        
        # Resize if image is too small (upscale for better OCR)
        min_dimension = 1200
        if min(height, width) < min_dimension:
            scale = min_dimension / min(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            print(f"Upscaled to: {new_width}x{new_height}")
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Very light contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Save preprocessed image with Windows-compatible path
        base_path, ext = os.path.splitext(normalized_path)
        preprocessed_path = f"{base_path}_preprocessed{ext}"
        # Normalize path
        preprocessed_path = os.path.normpath(preprocessed_path)
        if platform.system() == 'Windows':
            preprocessed_path = preprocessed_path.replace('/', '\\')
        
        cv2.imwrite(preprocessed_path, enhanced)
        print(f"Preprocessed image saved to: {preprocessed_path}")
        
        return preprocessed_path
    else:
        # Full preprocessing - more aggressive
        print("Applying full preprocessing...")
        
        # Resize if needed
        min_dimension = 1200
        if min(height, width) < min_dimension:
            scale = min_dimension / min(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            print(f"Upscaled to: {new_width}x{new_height}")
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)
        
        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Save preprocessed image with Windows-compatible path
        base_path, ext = os.path.splitext(normalized_path)
        preprocessed_path = f"{base_path}_preprocessed{ext}"
        # Normalize path
        preprocessed_path = os.path.normpath(preprocessed_path)
        if platform.system() == 'Windows':
            preprocessed_path = preprocessed_path.replace('/', '\\')
        
        cv2.imwrite(preprocessed_path, enhanced)
        print(f"Preprocessed image saved to: {preprocessed_path}")
        
        return preprocessed_path

def get_ocr_model():
    """Lazy load OCR model with optimized settings"""
    global _ocr_model
    if _ocr_model is None:
        print("Loading PaddleOCR model...")
        _ocr_model = PaddleOCR(
            lang='ar',  # Arabic includes English support
            use_angle_cls=True,  # Enable angle classification
            # Optimized detection parameters
            det_db_thresh=0.3,
            det_db_box_thresh=0.6,
            det_db_unclip_ratio=1.5,
        )
        print("PaddleOCR model loaded successfully!")
    return _ocr_model


def extract_lines_from_paddle_result(result, min_confidence: float) -> tuple[list, str, float, int]:
    """
    PaddleOCR return shape differs by version:
    - Classic: result = [[ [box, (text, score)], ... ]]  (per image)
    - New / PaddleX-style: result = [{ 'rec_texts': [...], 'rec_scores': [...] }, ...]
    """
    lines: list = []
    full_text = ""
    total_confidence = 0.0
    processed_lines = 0

    if not result:
        return lines, full_text, 0.0, 0

    first = result[0] if isinstance(result, (list, tuple)) and len(result) > 0 else result

    # Dict-style (newer pipelines)
    if isinstance(first, dict):
        rec_texts = first.get("rec_texts") or first.get("text") or []
        rec_scores = first.get("rec_scores") or first.get("score") or []
        if not isinstance(rec_texts, (list, tuple)):
            rec_texts = []
        if not isinstance(rec_scores, (list, tuple)):
            rec_scores = []
        for idx, text in enumerate(rec_texts):
            if text is None:
                continue
            text = str(text).strip()
            confidence = float(rec_scores[idx]) if idx < len(rec_scores) else 0.0
            if text and confidence >= min_confidence:
                lines.append({"text": text, "confidence": round(confidence, 3)})
                full_text += text + "\n"
                total_confidence += confidence
                processed_lines += 1
        return lines, full_text.strip(), total_confidence, processed_lines

    # List-style (classic ocr.ocr output)
    if isinstance(first, list):
        for item in first:
            if not item or not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            text_part = item[1]
            text = ""
            confidence = 0.0
            if isinstance(text_part, (list, tuple)) and len(text_part) >= 2:
                text = str(text_part[0] or "").strip()
                try:
                    confidence = float(text_part[1])
                except (TypeError, ValueError):
                    confidence = 0.0
            elif isinstance(text_part, str):
                text = text_part.strip()
                confidence = 1.0
            if text and confidence >= min_confidence:
                lines.append({"text": text, "confidence": round(confidence, 3)})
                full_text += text + "\n"
                total_confidence += confidence
                processed_lines += 1
        return lines, full_text.strip(), total_confidence, processed_lines

    print(f"Unexpected OCR result type: {type(first)}")
    return lines, full_text, 0.0, 0

@app.get("/")
async def root():
    return {
        "message": "OCR Service is running",
        "status": "ok",
        "supported_languages": ["Arabic", "English"]
    }

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "ocr"}

@app.post("/warm")
async def warm_model():
    """Pre-load PaddleOCR model into memory. Call after login to eliminate cold-start delay."""
    try:
        get_ocr_model()
        return {"status": "ready"}
    except Exception as e:
        return {"status": "warming", "detail": str(e)}

@app.post("/ocr")
async def ocr_image(
    file: UploadFile = File(...),
    preprocess: bool = False,
    min_confidence: float = 0.3
):
    """
    Extract text from an image using PaddleOCR.
    Supports Arabic and English text.
    
    Parameters:
    - file: Image file to process
    - preprocess: Apply light image preprocessing (default: False - try True if accuracy is low)
    - min_confidence: Minimum confidence score to include text (0.0-1.0, default: 0.3)
    
    Returns:
    {
        "text": "extracted text",
        "lines": [{"text": "line1", "confidence": 0.95}, ...],
        "full_text": "complete text with line breaks",
        "line_count": 5,
        "average_confidence": 0.87
    }
    """
    preprocessed_path = None
    try:
        # Validate file type
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(
                status_code=400,
                detail="File must be an image (jpg, png, etc.)"
            )
        
        # Save uploaded file temporarily
        # Use Windows-compatible temp directory
        temp_dir = tempfile.gettempdir()
        file_ext = os.path.splitext(file.filename or 'image.jpg')[1] or '.jpg'
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=file_ext, dir=temp_dir)
        try:
            content = await file.read()
            temp_file.write(content)
            temp_file.close()
            
            # Normalize path for Windows compatibility
            image_path = os.path.normpath(temp_file.name)
            if platform.system() == 'Windows':
                # Ensure forward slashes are converted to backslashes on Windows
                image_path = image_path.replace('/', '\\')
            
            # Preprocess image if enabled
            if preprocess:
                print("Applying light preprocessing...")
                preprocessed_path = preprocess_image(image_path, light_preprocessing=True)
                # Normalize preprocessed path
                preprocessed_path = os.path.normpath(preprocessed_path)
                if platform.system() == 'Windows':
                    preprocessed_path = preprocessed_path.replace('/', '\\')
                image_path = preprocessed_path
            
            # Get OCR model (lazy loaded)
            ocr_model = get_ocr_model()
            
            # Run OCR (cls=True matches use_angle_cls for classic API)
            print(f"Running OCR on: {image_path}")
            try:
                result = ocr_model.ocr(image_path, cls=True)
            except TypeError:
                result = ocr_model.ocr(image_path)

            lines, full_text, total_confidence, processed_lines = extract_lines_from_paddle_result(
                result, min_confidence
            )
            print(f"Parsed {processed_lines} lines above confidence {min_confidence}")

            avg_confidence = total_confidence / processed_lines if processed_lines > 0 else 0.0
            
            return {
                "text": full_text.strip(),
                "lines": lines,
                "full_text": full_text.strip(),
                "line_count": len(lines),
                "average_confidence": round(avg_confidence, 3),
                "preprocessing_applied": preprocess
            }
        finally:
            # Clean up temp files with Windows path handling
            temp_path = os.path.normpath(temp_file.name)
            if platform.system() == 'Windows':
                temp_path = temp_path.replace('/', '\\')
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception as e:
                    print(f"Warning: Could not delete temp file {temp_path}: {e}")
            
            if preprocessed_path:
                preprocessed_path_normalized = os.path.normpath(preprocessed_path)
                if platform.system() == 'Windows':
                    preprocessed_path_normalized = preprocessed_path_normalized.replace('/', '\\')
                if os.path.exists(preprocessed_path_normalized):
                    try:
                        os.remove(preprocessed_path_normalized)
                    except Exception as e:
                        print(f"Warning: Could not delete preprocessed file {preprocessed_path_normalized}: {e}")
                
    except Exception as e:
        print(f"OCR Error: {str(e)}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"OCR processing failed: {str(e)}"
        )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9000)
