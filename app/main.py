"""
Raccoon Detector FastAPI Application
Eğitilmiş modeli HTTP API olarak sunar
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import os

from .model import load_model, predict, LABELS

# FastAPI uygulaması
app = FastAPI(
    title="Raccoon Detector API",
    description="ResNet50 tabanlı rakun tespit API'si",
    version="1.0.0"
)

# Model yolu
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/models/raccoon_detector.pth")

# Global model değişkeni
model = None


@app.on_event("startup")
async def startup_event():
    """Uygulama başladığında modeli yükle"""
    global model
    print(f"Model yükleniyor: {MODEL_PATH}")
    model = load_model(MODEL_PATH)
    print("Model başarıyla yüklendi!")


@app.get("/")
async def root():
    """Ana sayfa"""
    return {
        "message": "Raccoon Detector API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "API sağlık kontrolü",
            "/predict": "Görüntü üzerinde tahmin yap (POST)"
        }
    }


@app.get("/health")
async def health_check():
    """API sağlık kontrolü"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "labels": LABELS
    }


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    """
    Yüklenen görüntü üzerinde rakun tespiti yapar.
    
    Args:
        file: Yüklenecek görüntü dosyası (jpg, png vb.)
    
    Returns:
        JSON formatında tahmin sonucu:
        {
            "label": "raccoon",
            "confidence": 0.95,
            "bbox": {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.6}
        }
    """
    global model
    
    # Model yüklü mü kontrol et
    if model is None:
        raise HTTPException(status_code=503, detail="Model henüz yüklenmedi")
    
    # Dosya türü kontrolü
    allowed_types = ["image/jpeg", "image/png", "image/jpg", "image/webp"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Desteklenmeyen dosya türü: {file.content_type}. İzin verilenler: {allowed_types}"
        )
    
    try:
        # Dosyayı oku
        image_bytes = await file.read()
        
        # Tahmin yap
        result = predict(model, image_bytes)
        
        return JSONResponse(content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Tahmin sırasında hata: {str(e)}")
