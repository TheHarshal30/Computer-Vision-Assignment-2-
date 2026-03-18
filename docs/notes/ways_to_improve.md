# Improving Model Accuracy (\>90%) Under 5MB Constraint

These steps focus on improving dataset quality, training strategy, and
evaluation to push accuracy beyond 90% while keeping the model size
under 5MB.

------------------------------------------------------------------------

## 1. Increase Dataset Size (Highest Impact)

Current dataset: **2635 images** --- too small for strong
generalization.

Target dataset size:

-   Car: \~1500 images
-   Bus: \~1200 images
-   Truck: \~1200 images
-   Bike: \~1200 images
-   None: \~2000 images

Target total: **7000--8000 images**

Ways to expand:

-   Scrape additional images using `icrawler`
-   Use vehicle crops from **COCO**
-   Use vehicle crops from **BDD dataset**
-   Augment existing images

------------------------------------------------------------------------

## 2. Strengthen the "None" Class

The **None class** is critical.

Include images of:

-   Roads
-   Buildings
-   Pedestrians
-   Traffic lights
-   Trees
-   Empty highways
-   Sidewalks
-   Non‑vehicle street scenes

### Hard Negatives (Highly Effective)

1.  Take an image that contains a vehicle.
2.  Crop a region **without the vehicle**.
3.  Label that crop as **None**.

These samples help the model learn what *not* to classify as vehicles.

Recommended:

**None class ≥ each vehicle class**

------------------------------------------------------------------------

## 3. Apply Strong Data Augmentation

Street images vary heavily in lighting and angle.

Recommended augmentations:

-   RandomHorizontalFlip
-   ColorJitter
-   RandomBrightness/Contrast
-   RandomRotation (±10°)
-   RandomAffine
-   RandomResizedCrop

Typical pipeline:

Resize → RandomResizedCrop → Flip → ColorJitter → Normalize

------------------------------------------------------------------------

## 4. Clean Dataset Labels

Noise reduces accuracy.

Manual check:

-   Inspect \~100 random images per class
-   Remove:
    -   incorrect labels
    -   extremely blurry images
    -   images with multiple vehicles

Training data should match assignment assumption: **each image contains
at most one vehicle.**

------------------------------------------------------------------------

## 5. Balance Classes

CNNs perform poorly on imbalanced datasets.

Suggested distribution:

Car \~1500\
Bus \~1200\
Truck \~1200\
Bike \~1200\
None \~2000

Undersample overly large classes.

------------------------------------------------------------------------

## 6. Increase Training Resolution

Inference uses **32×32**, but training at slightly higher resolution
helps.

Train using:

**64×64 images**

Then resize to **32×32 during inference**.

Benefits:

-   richer feature learning
-   minimal computational cost increase

------------------------------------------------------------------------

## 7. Use Transfer Learning Properly

Best strategy:

1.  Load **ImageNet pretrained MobileNetV2**
2.  Freeze backbone
3.  Train classifier head (5 epochs)
4.  Unfreeze network
5.  Fine‑tune with lower learning rate

Suggested learning rates:

-   Head training: `1e-3`
-   Fine‑tuning: `3e-4`
-   Final epochs: `1e-4`

------------------------------------------------------------------------

## 8. Enable Label Smoothing

Helps prevent overconfident predictions.

Example:

    CrossEntropyLoss(label_smoothing=0.1)

Typical improvement: **2--4% accuracy**.

------------------------------------------------------------------------

## 9. Use Mixup or CutMix

Effective for small datasets.

Mixup concept:

-   Blend two images
-   Blend their labels proportionally

This forces the model to learn **robust features instead of memorizing
images**.

------------------------------------------------------------------------

## 10. Save Best Validation Checkpoint

Always save the best performing model:

    if val_acc > best_accuracy:
        save_model()

Do not automatically submit the last epoch model.

------------------------------------------------------------------------

## 11. Test-Time Augmentation (TTA)

At inference time:

1.  Predict using original image
2.  Predict using horizontally flipped image
3.  Average predictions

Typical improvement: **1--2% accuracy**.

------------------------------------------------------------------------

## 12. Verify Model Size Before Submission

Ensure the model file meets assignment constraints.

Example check:

    ls -lh student_model.pth

Requirement:

**Model size \< 5MB**

------------------------------------------------------------------------

## Practical Summary

To reach **85--92% accuracy**, focus on:

1.  Expanding dataset to **\~7000 images**
2.  Improving the **None class**
3.  Using **strong data augmentation**

Architecture changes are usually less impactful than improving dataset
quality.
