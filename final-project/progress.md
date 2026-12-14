# CSC173 Deep Computer Vision Project Progress Report

**Student:** Kilmer Douglas Bernardo A. Danganan, 2023-1721\
**Date:** December 13, 2026  
**Repository:** (https://github.com/s1rius1959/Danganan-csc173-repository)

## Current Status

| Milestone | Status | Notes |
|---|---|---|
| Dataset preparation | Complete | Prepared separate BeachLitter, StreetView-Waste, and TACO workflows. |
| Baseline/model experiments | Complete | Trained traditional Random Forest baselines for BeachLitter and StreetView-Waste, plus a TACO Mask R-CNN. |
| Model evaluation | Complete for current experiments | BeachLitter and TACO final test evaluations are complete. Both StreetView candidates now have held-out test results; the original pilot remains the selected candidate. |
| Application | First inference-capable prototype implemented | Three separate workflows support the matching model-loading and image-prediction pipelines. The app defaults to the expanded StreetView checkpoint to make that experiment usable; the report continues to identify the original pilot as the selected candidate. Local verification with downloaded artifacts remains pending. |
| Final report and demo | In progress / pending | Document results and limitations; prepare the required demonstration. |

## 1. Dataset Progress

The datasets have different annotations and objectives, so they are treated as separate tasks rather than combined into one training set.

| Dataset | Prepared data and task |
|---|---|
| BeachLitter | 3,500 images and corresponding masks; binary artificial-litter segmentation. A 2,800/700 development/test split was used. |
| StreetView-Waste | Sequence-separated Overflow pilot: 509 training images, 55 validation images, and 65 test images. Overflow polygons provide masks; container boxes are used to define a validation ROI. |
| TACO | 1,500 images, 4,784 annotations, and 10 grouped litter classes. Split: 1,061 train, 230 validation, and 209 test images. |

## 2. Model Experiments and Results

### BeachLitter

A traditional OpenCV Random Forest using color and texture features was evaluated on the 700-image held-out test set. At the selected threshold of 0.95:

| Metric | Test result |
|---|---:|
| IoU | 0.0423 |
| Dice | 0.0811 |
| Precision | 0.0695 |
| Recall | 0.0974 |
| Mean absolute coverage error | 1.6292 percentage points |

The baseline performance is weak and should be presented as an experimental prototype, not a reliable litter detector.

### StreetView-Waste Overflow

An OpenCV RTrees pixel classifier was trained with nine color/texture features. The original pilot used 259 training images. An expanded model used 509 training images, with validation and test splits unchanged.

On validation using container boxes expanded by 50% (the selected ROI policy), the original pilot achieved IoU 0.0684 and Dice 0.1281 at threshold 0.95. The expanded model achieved IoU 0.0591 and Dice 0.1116 at the same threshold. The original pilot remains the selected model because the expanded training experiment did not improve validation IoU. The expanded model is retained as a separate experiment.

The original pilot's held-out test results were IoU 0.0375, Dice 0.0723, precision 0.0442, recall 0.1989, and ROI coverage MAE 2.4201 percentage points. The expanded model was then evaluated once on the same 65-image test split using the fixed 0.95 validation threshold and 50%-expanded ground-truth container ROI. It achieved IoU 0.0338, Dice 0.0654, precision 0.0385, recall 0.2175, and ROI coverage MAE 3.2067 percentage points. The expanded model has lower IoU, Dice, and precision, but higher recall and coverage error; the original pilot remains the selected candidate. Do not tune on the test set. These ROI metrics use annotated container boxes; arbitrary uploads need a user-selected ROI or a separate container detector.

### TACO Instance Segmentation

A COCO-pretrained Mask R-CNN ResNet-50 FPN v2 was trained for 10 grouped classes. The selected checkpoint is the first 800-pixel augmentation checkpoint:

`outputs/taco_maskrcnn/highres_finetune/augmentation/augmented_finetune_epoch_1.pth`

Final evaluation on the 209-image test split at a maximum image side of 800 pixels:

| Metric | Test result |
|---|---:|
| Bounding-box AP | 13.06% |
| Bounding-box AP50 | 18.52% |
| Mask AP | 11.95% |
| Mask AP50 | 17.79% |

These are modest prototype results. The test split has been used for final evaluation and must not be used for further model tuning.

## 3. Challenges and Resolutions

| Challenge | Resolution / current limitation |
|---|---|
| Colab runtime resets and GPU availability limits | Persist models, datasets, and metrics in Google Drive. TACO training/evaluation uses a GPU; the StreetView and BeachLitter Random Forest workflows can run on CPU. |
| CUDA memory during TACO evaluation | Resize inputs to a controlled maximum side and process one image at a time. |
| OpenCV RTrees unavailable in some runtimes | Install `opencv-contrib-python-headless==4.12.0.88`, restart the runtime, and verify `cv2.ml.RTrees_create` is available. |
| Different dataset labels and targets | Keep the three model workflows separate and expose them as separate app choices. |
| StreetView ROI depends on ground-truth container boxes | State this limitation; a practical app needs a user-selected ROI or a separate container detector. |
| Low segmentation/detection metrics | Report results honestly as baselines/prototypes; do not imply production-level accuracy. |

## 4. Next Steps

- [x] Build the first application version with separate BeachLitter, StreetView-Waste Overflow, and TACO workflows.
- [x] Use a user-selected StreetView ROI for arbitrary uploads; a separate container detector remains a possible future improvement.
- [ ] Download the selected model artifacts from Google Drive and verify each workflow with representative images.
- [ ] Write the final README and project report with dataset-specific methods, metrics, and limitations.
- [ ] Prepare and record the required project demonstration.

## 5. Reproducibility and File Management

Model artifacts and results are stored in Google Drive under:

`/content/drive/MyDrive/CSC173_Final_Project/`

Keep large datasets, checkpoints, and generated outputs out of the GitHub repository; use `.gitignore` and confirm that model files are not already tracked before publishing. The notebook should document the required dependencies and Drive paths. Replace the student and repository placeholders above before submission.
