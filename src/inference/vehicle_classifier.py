from pathlib import Path
import sys

import torch
from torchvision import transforms
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.student_model import StudentMobileNetV2, load_compact_state_dict

# -----------------------------
# Class Index Mapping (consistent across all submissions)
# -----------------------------
CLASS_IDX = {
    0: "Bus",
    1: "Truck",
    2: "Car",
    3: "Bike",
    4: "None"
}

# -----------------------------
# Inference Class
# DONT CHANGE THE INTERFACE OF THE CLASS
# -----------------------------
class VehicleClassifier:
    def __init__(self, model_path=None):
        self.device = torch.device("cpu")
        self.model = StudentMobileNetV2(num_classes=len(CLASS_IDX), width_mult=0.5)
        if model_path:
            state_dict = torch.load(model_path, map_location=self.device)
            load_compact_state_dict(self.model, state_dict)
        self.model.eval()

        # Preprocessing pipeline
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image_path: str) -> int:
        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(tensor)
            flipped_outputs = self.model(torch.flip(tensor, dims=[3]))
            outputs = (outputs + flipped_outputs) / 2.0
            _, predicted = torch.max(outputs, 1)
        return predicted.item()

# -----------------------------
# Example Usage
# -----------------------------
if __name__ == "__main__":
    from src.project_paths import CHECKPOINTS_DIR, TEST_IMAGES_DIR

    classifier = VehicleClassifier(model_path=CHECKPOINTS_DIR / "student_model.pth")
    idx = classifier.predict(TEST_IMAGES_DIR / "pexels-photo-10560918.jpeg")
    print(f"Predicted Class Index: {idx}, Label: {CLASS_IDX[idx]}")
