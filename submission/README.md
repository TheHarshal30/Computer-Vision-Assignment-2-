# Robust CNN Based Image Classification under Memory Constraints

This submission contains a compact CNN-based vehicle classifier designed for the assignment requirement of staying under a 5 MB model size limit while running inference on CPU.

## Submission Contents

- `vehicle_classifier.py`: inference entry point with the required `VehicleClassifier` class
- `student_model.pth`: trained model weights used for evaluation
- `report.pdf`: assignment report
- `README.md`: submission notes and usage instructions

## Class Index Mapping

The classifier returns the following integer labels:

- `0`: Bus
- `1`: Truck
- `2`: Car
- `3`: Bike
- `4`: None

## Model Summary

- Backbone: compact MobileNetV2-style student network
- Width multiplier: `0.5`
- Input resolution used at inference: `256 x 256`
- Inference device: CPU
- Test-time inference: original image prediction averaged with horizontal-flip prediction
- Model size: approximately `2.96 MB`

## Requirements

The code expects the following Python packages:

- `torch`
- `torchvision`
- `Pillow`

## Usage

Example:

```python
from vehicle_classifier import VehicleClassifier

classifier = VehicleClassifier(model_path="student_model.pth")
prediction = classifier.predict("path/to/image.jpg")
print(prediction)
```

The `predict` method accepts an image path and returns a class index from `0` to `4`.

## Notes

- Inference is implemented to run on CPU.
- The submitted weights file is below the assignment memory limit.
- The model definition is embedded directly inside `vehicle_classifier.py`, so no extra Python dependency file is needed for inference.
