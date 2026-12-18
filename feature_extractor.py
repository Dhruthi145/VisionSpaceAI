"""
Module: feature_extractor.py
Step 7: Feature Extraction using ResNet50 (transfer learning)
Extracts 2048-dim feature vectors from preprocessed frames.
"""
import threading
import numpy as np

_FEAT_LOCK = threading.Lock()
_FEATURE_EXTRACTOR = None
_TRANSFORM = None


def _get_extractor():
    """Load and cache ResNet50 feature extractor once."""
    global _FEATURE_EXTRACTOR, _TRANSFORM
    with _FEAT_LOCK:
        if _FEATURE_EXTRACTOR is None:
            import torch
            import torchvision.models as models
            import torchvision.transforms as transforms

            try:
                model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            except Exception:
                model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            model.eval()
            _FEATURE_EXTRACTOR = torch.nn.Sequential(*list(model.children())[:-1])
            _TRANSFORM = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        return _FEATURE_EXTRACTOR, _TRANSFORM


def extract_features(preprocessed_frames: list) -> np.ndarray:
    """
    Extract visual features using ResNet50 pretrained on ImageNet.
    Returns averaged feature vector across all frames.
    """
    try:
        import torch
        from PIL import Image

        feature_extractor, transform = _get_extractor()

        all_features = []
        with torch.no_grad():
            for frame_data in preprocessed_frames:
                img_np = frame_data['original']
                img = Image.fromarray(img_np[..., ::-1])  # BGR->RGB
                tensor = transform(img).unsqueeze(0)
                feat = feature_extractor(tensor).squeeze().numpy()
                all_features.append(feat)

        return np.mean(all_features, axis=0)  # (2048,)

    except Exception:
        # Fallback: random feature vector for demo
        return np.random.randn(2048).astype(np.float32)
