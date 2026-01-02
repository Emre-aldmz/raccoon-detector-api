"""
Raccoon Object Detector Model
ResNet50 tabanlı nesne algılama modeli
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights
import cv2
import numpy as np
from PIL import Image
import io


class ObjectDetector(nn.Module):
    """
    ResNet50 tabanlı Object Detector modeli.
    Bounding box ve sınıf tahmini yapar.
    """
    
    def __init__(self, num_classes=2):
        super(ObjectDetector, self).__init__()
        
        # ResNet50 backbone
        resnet = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        
        # Bounding box regressor (x, y, w, h)
        self.bbox_regressor = nn.Sequential(
            nn.Linear(2048, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
            nn.Sigmoid()
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(2048, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        bbox = self.bbox_regressor(x)
        cls = self.classifier(x)
        return bbox, cls


# Sınıf etiketleri
LABELS = ["background", "raccoon"]


def load_model(model_path: str, device: str = None) -> ObjectDetector:
    """
    Eğitilmiş modeli yükler.
    
    Args:
        model_path: Model dosyasının yolu (.pth)
        device: Kullanılacak cihaz (cuda/cpu)
    
    Returns:
        Yüklenmiş model
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = ObjectDetector(num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    return model


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """
    Görüntüyü model için hazırlar.
    
    Args:
        image_bytes: Görüntü dosyasının byte verisi
    
    Returns:
        224x224 boyutunda normalize edilmiş tensor
    """
    # Bytes'ı numpy array'e çevir
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # BGR -> RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Orijinal boyutları sakla
    original_height, original_width = image.shape[:2]
    
    # 224x224'e yeniden boyutlandır
    image_resized = cv2.resize(image, (224, 224))
    
    # Tensor'a çevir ve normalize et
    img_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
    
    return img_tensor.unsqueeze(0), (original_width, original_height)


def predict(model: ObjectDetector, image_bytes: bytes, device: str = None) -> dict:
    """
    Görüntü üzerinde tahmin yapar.
    
    Args:
        model: Yüklenmiş ObjectDetector modeli
        image_bytes: Görüntü dosyasının byte verisi
        device: Kullanılacak cihaz
    
    Returns:
        JSON formatında tahmin sonucu:
        {
            "label": "raccoon",
            "confidence": 0.95,
            "bbox": {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.6}
        }
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Görüntüyü hazırla
    img_tensor, (orig_w, orig_h) = preprocess_image(image_bytes)
    img_tensor = img_tensor.to(device)
    
    # Tahmin yap
    with torch.no_grad():
        pred_bbox, pred_cls = model(img_tensor)
    
    # Softmax ile olasılıkları hesapla
    probabilities = torch.softmax(pred_cls, dim=1)
    confidence, predicted_class = torch.max(probabilities, dim=1)
    
    # Bbox değerlerini al (0-1 arası normalize)
    bbox = pred_bbox[0].cpu().numpy()
    
    # Sonucu JSON formatında döndür
    result = {
        "label": LABELS[predicted_class.item()],
        "confidence": round(float(confidence.item()), 4),
        "bbox": {
            "x": round(float(bbox[0]), 4),
            "y": round(float(bbox[1]), 4),
            "width": round(float(bbox[2]), 4),
            "height": round(float(bbox[3]), 4)
        }
    }
    
    return result
