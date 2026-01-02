# Raccoon Detector API

ResNet50 tabanlı rakun tespit modeli, FastAPI ile Docker üzerinde sunulmaktadır.

## 🚀 Hızlı Başlangıç

### Gereksinimler
- Docker
- Docker Compose

### Çalıştırma

```bash
# Repo'yu klonla
git clone https://github.com/KULLANICI_ADI/raccoon-detector-api.git
cd raccoon-detector-api

# Docker ile başlat
docker-compose up
```

API http://localhost:7001 adresinde çalışacaktır.

## 📡 API Endpoints

### GET /
Ana sayfa - API bilgisi

### GET /health
Sağlık kontrolü

**Örnek Yanıt:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "labels": ["background", "raccoon"]
}
```

### POST /predict
Görüntü üzerinde rakun tespiti yapar.

**İstek:**
- `file`: Görüntü dosyası (jpg, png, webp)

**Örnek Yanıt:**
```json
{
  "label": "raccoon",
  "confidence": 0.9523,
  "bbox": {
    "x": 0.1234,
    "y": 0.2345,
    "width": 0.5678,
    "height": 0.6789
  }
}
```

## 🧪 Test

```bash
# Health check
curl http://localhost:7001/health

# Görüntü ile tahmin
curl -X POST -F "file=@test_image.jpg" http://localhost:7001/predict
```

Veya tarayıcıda Swagger UI: http://localhost:7001/docs

## 📁 Proje Yapısı

```
raccoon-detector-api/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI endpoints
│   └── model.py         # ObjectDetector + inference
├── models/
│   └── raccoon_detector.pth
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 🔧 Teknolojiler

- **FastAPI** - Web framework
- **PyTorch** - Deep learning
- **ResNet50** - Transfer learning backbone
- **Docker** - Containerization

## 📝 Model Bilgisi

- **Mimari**: ResNet50 + Custom Heads
- **Eğitim Verisi**: Kaggle Raccoon Detection Dataset
- **Sınıflar**: background, raccoon
- **Girdi Boyutu**: 224x224 RGB
