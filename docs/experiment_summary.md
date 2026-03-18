# Experiment Summary

This document records the main experiments tried in this repository so far, what changed in each run, and the results observed.

## Current Best Result

- Best run: rebalanced imported dataset + `width_mult=0.5` + `256x256` + stronger color jitter + MixUp + TTA
- Best validation / evaluation accuracy: `92.6%` on `1420` validation images
- Model size: `2.961 MB`
- Parameters: `694,085`
- Status: under the `5 MB` assignment limit

## Experiment Timeline

| # | Experiment | Dataset | Main Changes | Best / Final Result | Model Size | Notes |
|---|---|---|---|---:|---:|---|
| 1 | Original small-data student run | Train `2113`, Val `522` | Small original dataset, MobileNetV2 student, pretrained warm start | `72.41%` | `2.961 MB` | Good `Bike`/`None`, weak `Truck` |
| 2 | BDD baseline | Train `7100`, Val `1420` | Compact `width_mult=0.35`, balanced BDD-style dataset | `67.54%` | `1.775 MB` | More data, but weaker than hoped |
| 3 | BDD + class-weighted loss | Train `7100`, Val `1420` | Added weighted cross-entropy | `63.31%` | `1.775 MB` | Worst result |
| 4 | BDD strict filtering | Train `7100`, Val `1420` | Stricter crop filtering for cleaner vehicles | `74.08%` | `1.775 MB` | Best of the early BDD runs |
| 5 | BDD stricter filtering | Train `6466`, Val `1253` | Even more aggressive filtering | `72.71%` | `1.775 MB` | Slightly worse than strict |
| 6 | Imported external data + rebalance | Train `7100`, Val `1420` | Added `cars`, `motorbike`, and labeled `bus and truck`, then rebalanced | `77.75%` | `1.775 MB` | Big gains on `Car`, `Bike`, `None` |
| 7 | Wider model + higher resolution | Train `7100`, Val `1420` | `width_mult=0.5`, `128x128` | `85.70%` | `2.961 MB` | Major improvement on `Bus` and `Truck` |
| 8 | Stronger augmentation + TTA | Same rebalanced data | Stronger lighting/contrast augmentation, horizontal-flip TTA | Intermediate step before latest best | `2.961 MB` | Folded into final `256x256` run |
| 9 | `256x256` + MixUp + stronger color jitter + TTA | Train `7100`, Val `1420` | `256x256`, MixUp (`p=0.3`, `alpha=0.2`), stronger jitter, TTA | `92.6%` | `2.961 MB` | Best overall result so far |

## Detailed Results

### 1. Original Small-Data Student Run

Evidence:
- [`training_log.txt`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/training_log.txt)
- [`test_out.txt`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/test_out.txt)

Setup:
- Train samples: `2113`
- Val samples: `522`
- Student model parameters: `694,085`
- Model size: `2.961 MB`
- Pretrained MobileNetV2 warm start
- Two-phase training: head warm-up, then full fine-tuning

Result:
- Best validation accuracy: `72.41%`
- Per-class evaluation:

| Class | Accuracy |
|---|---:|
| Bus | `80.6%` |
| Truck | `49.5%` |
| Car | `62.7%` |
| Bike | `83.0%` |
| None | `83.7%` |

Takeaway:
- The model already handled `Bike` and `None` well.
- `Truck` was the main failure point from the start.

### 2. BDD Baseline

Evidence:
- [`training_baseline_bdd.log`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/training_baseline_bdd.log)

Setup:
- Train samples: `7100`
- Val samples: `1420`
- Compact student model with `width_mult=0.35`
- Model size: `1.775 MB`

Result:
- Best validation accuracy: `67.54%`

Takeaway:
- More data alone did not solve the problem.
- Data quality mattered more than raw sample count.

### 3. BDD + Class-Weighted Loss

Evidence:
- [`training_weighted.log`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/training_weighted.log)

Setup:
- Same BDD-scale dataset as baseline
- Weighted cross-entropy
- Logged weights:
  - `Bus`: `1.420`
  - `Truck`: `1.420`
  - `Car`: `0.947`
  - `Bike`: `1.183`
  - `None`: `0.639`

Result:
- Best validation accuracy: `63.31%`

Takeaway:
- Class weighting hurt rather than helped.

### 4. BDD Strict Filtering

Evidence:
- [`training_strict_bdd.log`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/training_strict_bdd.log)
- [`test_strict_bdd.log`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/test_strict_bdd.log)

Setup:
- Train samples: `7100`
- Val samples: `1420`
- Stricter filtering for occluded / truncated / overlapping vehicle crops
- Model size: `1.775 MB`

Result:
- Best validation accuracy: `74.08%`
- Per-class evaluation:

| Class | Accuracy |
|---|---:|
| Bus | `65.8%` |
| Truck | `64.6%` |
| Car | `67.3%` |
| Bike | `81.7%` |
| None | `85.2%` |

Takeaway:
- Cleaner vehicle crops clearly improved the hard classes.

### 5. BDD Stricter Filtering

Evidence:
- [`training_stricter_bdd.log`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/training_stricter_bdd.log)

Setup:
- Train samples: `6466`
- Val samples: `1253`
- More aggressive sample removal than the strict version

Result:
- Best validation accuracy: `72.71%`

Takeaway:
- Filtering helped, but over-filtering removed too much useful data.

### 6. Imported External Data + Rebalance

Evidence:
- user-reported training output
- user-reported validation output
- [`import_external_data.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/import_external_data.py)
- [`rebalance_dataset.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/rebalance_dataset.py)

Data sources added:
- `cars` -> `Car`
- `motorbike` -> `Bike`
- `bus and truck` -> cropped `Bus` and `Truck` using `df.csv`

Rebalanced dataset:
- Train: `Bus 1200`, `Truck 1200`, `Car 1500`, `Bike 1200`, `None 2000`
- Val: `Bus 240`, `Truck 240`, `Car 300`, `Bike 240`, `None 400`

Result:
- Best validation accuracy: `77.75%`
- Per-class evaluation:

| Class | Accuracy |
|---|---:|
| Bus | `63.3%` |
| Truck | `52.1%` |
| Car | `84.7%` |
| Bike | `88.8%` |
| None | `90.0%` |

Takeaway:
- Imported data helped a lot for `Car`, `Bike`, and `None`.
- `Truck` was still the weakest class.

### 7. Wider Model + Higher Resolution

Evidence:
- user-reported training output
- user-reported confusion matrix / validation output
- current code changes in [`train.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/train.py), [`vehicle_classifier.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/vehicle_classifier.py), [`test_model.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/test_model.py), [`student_model.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/student_model.py)

Setup changes:
- Increased `width_mult` from `0.35` to `0.5`
- Increased input size from `96x96` to `128x128`
- Model parameters: `694,085`
- Model size: `2.961 MB`

Result:
- Best validation accuracy: `85.70%`
- Per-class evaluation implied by confusion matrix:

| Class | Accuracy |
|---|---:|
| Bus | `72.1%` |
| Truck | `73.8%` |
| Car | `90.0%` |
| Bike | `93.8%` |
| None | `93.0%` |

Takeaway:
- This was the biggest jump up to that point.
- Extra capacity and resolution substantially improved `Bus` and `Truck`.

### 8. Stronger Augmentation + TTA

Evidence:
- code changes in [`train.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/train.py)
- code changes in [`vehicle_classifier.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/vehicle_classifier.py)
- code changes in [`test_model.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/test_model.py)

Changes introduced:
- Stronger lighting and contrast augmentation
- Horizontal-flip test-time augmentation
- Validation during training updated to use TTA too

Result:
- No separate final metric was recorded for this step alone in the repo
- This change became part of the final stronger `256x256` experiment

Takeaway:
- This was an incremental improvement path, later combined with the best run.

### 9. `256x256` + MixUp + Stronger Color Jitter + TTA

Evidence:
- user-reported `test_256_mixup.log` output
- current code in [`train.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/train.py)
- current code in [`vehicle_classifier.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/vehicle_classifier.py)
- current code in [`test_model.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/test_model.py)

Setup changes relative to the `128x128` run:
- Increased input size to `256x256`
- Added MixUp with:
  - probability: `0.3`
  - alpha: `0.2`
- Stronger color jitter:
  - brightness: `0.4`
  - contrast: `0.4`
  - saturation: `0.3`
  - hue: `0.1`
- Kept horizontal-flip TTA

Result:
- Overall evaluation accuracy: `92.6%`
- Model size: `2.961 MB`
- Per-class evaluation:

| Class | Accuracy |
|---|---:|
| Bus | `87.1%` |
| Truck | `82.5%` |
| Car | `97.3%` |
| Bike | `95.4%` |
| None | `96.8%` |

Confusion highlights:
- `22` buses predicted as trucks
- `14` trucks predicted as buses
- `12` trucks predicted as cars

Takeaway:
- This is the best result so far.
- The previously difficult `Bus` vs `Truck` boundary improved a lot.
- Higher resolution, MixUp, and stronger appearance augmentation all appear to have helped.

## Current Code Configuration

From the current codebase:

- Model: `StudentMobileNetV2`
- Width multiplier: `0.5`
- Input size: `256x256`
- Loss: cross-entropy with label smoothing
- Training augmentation includes:
  - random crop
  - horizontal flip
  - strong color jitter
  - autocontrast
  - equalize
  - rotation
  - grayscale
  - random erasing
- MixUp:
  - probability `0.3`
  - alpha `0.2`
- Evaluation / inference:
  - original image prediction
  - horizontally flipped prediction
  - average logits

Relevant files:
- [`train.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/train.py)
- [`vehicle_classifier.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/vehicle_classifier.py)
- [`test_model.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/test_model.py)
- [`student_model.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/student_model.py)

## High-Level Conclusions

- The first major gains came from improving dataset quality and class balance.
- Importing extra class-specific data created a stronger base dataset.
- Moving from `width_mult=0.35` to `0.5` was a major win and still stayed well under `5 MB`.
- Increasing image resolution from `96x96` to `128x128`, and then to `256x256`, helped the hard vehicle distinctions.
- MixUp and stronger lighting/color augmentation helped improve generalization further.
- Horizontal-flip TTA improved final evaluation robustness.
- The hardest distinction throughout the project was `Bus` vs `Truck`, and the latest run improved that substantially.

## Files and Evidence Used

- [`training_log.txt`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/training_log.txt)
- [`training_baseline_bdd.log`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/training_baseline_bdd.log)
- [`training_weighted.log`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/training_weighted.log)
- [`training_strict_bdd.log`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/training_strict_bdd.log)
- [`training_stricter_bdd.log`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/training_stricter_bdd.log)
- [`test_out.txt`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/test_out.txt)
- [`test_strict_bdd.log`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/test_strict_bdd.log)
- [`import_external_data.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/import_external_data.py)
- [`rebalance_dataset.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/rebalance_dataset.py)
- [`train.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/train.py)
- [`vehicle_classifier.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/vehicle_classifier.py)
- [`test_model.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/test_model.py)
- [`student_model.py`](/home/harshal/cv_assignment%20/Memory_Constrained_Image_Classification_Assignment_2/student_model.py)
- user-reported outputs from the later rebalanced, wide-model, and `256x256` experiments

