import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import MobileNetV2
from PIL import Image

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


class StudentMobileNetV2(nn.Module):
    def __init__(self, num_classes: int = 5, width_mult: float = 0.5):
        super().__init__()
        backbone = MobileNetV2(width_mult=width_mult)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(backbone.last_channel, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def load_compact_state_dict(model: nn.Module, state_dict: dict) -> None:
    model_state = model.state_dict()
    compatible = {
        k: v
        for k, v in state_dict.items()
        if k in model_state and model_state[k].shape == v.shape
    }
    model_state.update(compatible)
    model.load_state_dict(model_state)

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
    classifier = VehicleClassifier(model_path="student_model.pth")  # load your trained weights
    idx = classifier.predict("test_image.jpg")
    print(f"Predicted Class Index: {idx}, Label: {CLASS_IDX[idx]}")
