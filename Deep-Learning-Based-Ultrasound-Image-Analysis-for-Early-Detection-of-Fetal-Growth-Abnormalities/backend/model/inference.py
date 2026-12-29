"""
Inference Pipeline Module
==========================
High-level inference wrapper for the fetal ultrasound classifiers.
Uses ResNet for classification and U-Net for segmentation/attention map.
"""

from .unet_model import FetalUltrasoundUNet
from .cnn_model import FetalUltrasoundCNN

class InferencePipeline:
    """Runs CNN inference, U-Net segmentation, and formats results for downstream modules."""

    def __init__(self, model_name="unet_resnet18", device="cpu"):
        self.classifier = FetalUltrasoundCNN(model_name="resnet50", device=device)
        self.segmenter = FetalUltrasoundUNet(device=device)
        self.device = device
        
        self.risk_labels = {
            0: "Low Risk",
            1: "Moderate Risk",
            2: "High Risk",
        }

    @property
    def model(self):
        return self.segmenter

    def run_inference(self, image_path):
        seg_prediction = self.segmenter.predict(image_path)
        prediction = self.classifier.predict(image_path)

        # Prefer the trained fetal ultrasound segmenter/classifier (fgr_unet_model.pth)
        if seg_prediction.get("success"):
            primary = seg_prediction
        elif prediction.get("success"):
            primary = prediction
        else:
            err = seg_prediction.get("error") or prediction.get("error") or "Inference failed"
            return {"status": "error", "message": err}

        pred_class = primary["predicted_class"]
        risk_level = primary.get("risk_level") or self.risk_labels.get(pred_class, "Unknown Risk")

        raw_probs = list(primary["all_probabilities"].values())
        risk_probs = primary.get("risk_probabilities") or (
            {self.risk_labels[i]: prob for i, prob in enumerate(raw_probs)} if len(raw_probs) == 3 else {}
        )

        embedding = primary.get("embedding")
        if embedding is None and prediction.get("success"):
            embedding = prediction.get("embedding")
        embedding_list = embedding.tolist() if hasattr(embedding, "tolist") else list(embedding or [])

        return {
            "status": "success",
            "image_path": str(image_path),
            "cnn_prediction": {
                "predicted_class": primary["predicted_class"],
                "class_label": primary["class_label"],
                "risk_level": risk_level,
                "confidence_percentage": round(primary["confidence"], 2),
                "all_probabilities": {
                    k: round(v, 2) for k, v in primary["all_probabilities"].items()
                },
                "risk_probabilities": {
                    k: round(v, 2) for k, v in risk_probs.items()
                },
                "condition_description": primary["condition_description"],
            },
            "attention_map": seg_prediction.get("attention_map") if seg_prediction.get("success") else None,
            "image_embedding": embedding_list,
            "model_info": self.segmenter.get_model_info() if seg_prediction.get("success") else self.classifier.get_model_info(),
        }

    def batch_inference(self, image_paths):
        return [self.run_inference(path) for path in image_paths]
