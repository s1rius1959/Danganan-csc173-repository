# Environmental Litter and Waste Overflow Assessment

**CSC173 Intelligent Systems Final Project**

**Mindanao State University - Iligan Institute of Technology**

**Student:** Kilmer Douglas Bernardo A. Danganan, 2023-1721

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)

## Abstract

This project investigates image-based assessment of visible litter and waste overflow using three separate computer-vision workflows. BeachLitter and StreetView-Waste use OpenCV Random Trees (RTrees) pixel classifiers with nine color and texture features, while TACO uses a fine-tuned Mask R-CNN ResNet-50 FPN v2 for ten grouped litter classes. The models are kept separate because their datasets, annotations, and prediction tasks differ. A Streamlit application lets a user choose a workflow, upload an image, inspect a predicted mask, and view image-space coverage; StreetView analysis requires a user-selected region of interest (ROI). On held-out data, BeachLitter achieved IoU 0.0423 and Dice 0.0811. The StreetView pilot achieved IoU 0.0375 and Dice 0.0723; the separately trained expanded model achieved IoU 0.0338 and Dice 0.0654. TACO reached 13.06% box AP and 11.95% mask AP. These results indicate weak or modest prototype performance, not reliable operational monitoring. The project contributes a reproducible comparison of these dataset-specific baselines and an inference-only application that presents their outputs with their limitations.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments and Results](#experiments-and-results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation and Use](#installation-and-use)
- [References](#references)

## Introduction

Litter and overflowing waste containers harm public spaces, coastlines, and community health, yet monitoring them still depends largely on manual inspection, which is slow and inconsistent. Computer vision offers a way to screen images for visible waste and to quantify how much of a scene it occupies. This project, developed for CSC173 Intelligent Systems, explores that idea using three public datasets: BeachLitter, StreetView-Waste, and TACO. Because each dataset has different annotations and goals, the project builds three separate workflows: two OpenCV Random Trees pixel classifiers and one Mask R-CNN instance-segmentation model. It also provides a local Streamlit app for trying them. The work is a prototype study of what these baselines can and cannot do, not a deployable monitoring system.

### Problem Statement

Litter scattered in outdoor spaces and waste accumulating around containers can be difficult to assess consistently by manual inspection. This project explores whether image segmentation can identify visible litter and estimate the portion of an image or analysis region occupied by predicted waste. The study uses existing public datasets; it does not claim to measure real-world waste mass, physical area, or exact container fill level.

### Objectives

- Segment visible artificial litter in BeachLitter images.
- Segment visible waste overflow in StreetView-Waste images and estimate coverage within an ROI.
- Detect and segment litter instances from TACO using ten grouped classes.
- Evaluate each workflow against its dataset's held-out annotations and report limitations.
- Provide a local app for image upload, prediction visualization, and image-space coverage estimates.

## Related Work

The project builds on public datasets designed for different litter-vision tasks. BeachLitter provides pixel-level beach-scene annotations, StreetView-Waste provides container and overflow annotations, and TACO provides instance annotations for litter in context [1–3]. These differences motivate separate task-specific pipelines rather than one combined model. For TACO, the project fine-tunes the Mask R-CNN family of instance-segmentation models [4]. The BeachLitter and StreetView baselines use OpenCV RTrees with hand-engineered color and texture features [5]. The work compares these practical baselines on the prepared project splits; it does not claim a new model architecture or a direct benchmark against every published method.

## Methodology

### Datasets

| Dataset | Prepared data and task | Split used |
|---|---|---|
| BeachLitter v2022 [1] | 3,500 images and corresponding masks; binary artificial-litter segmentation | 2,800 development, 700 test |
| StreetView-Waste [2] | Overflow polygons and container annotations; sequence-separated subset | 509 train, 55 validation, 65 test; the pilot used 259 training images |
| TACO [3] | 1,500 images, 4,784 annotations, grouped into 10 litter classes | 1,061 train, 230 validation, 209 test |

### Models and Training

**BeachLitter and StreetView-Waste:** OpenCV RTrees pixel classifiers use nine features per pixel: Lab color (3), HSV color (3), local grayscale mean, local grayscale standard deviation, and gradient magnitude. The notebook sets maximum tree depth to 18, minimum sample count to 10, and a 100-iteration termination criterion. Decision thresholds are selected using validation data; the reported test threshold is 0.95.

**TACO:** A COCO-pretrained Mask R-CNN ResNet-50 FPN v2 was adapted to ten grouped classes plus background. The selected checkpoint is the first 800-pixel augmentation fine-tuning checkpoint. The notebook uses SGD for fine-tuning; the augmentation phase uses learning rate 0.0002, momentum 0.9, and weight decay 0.0005. The checkpoint path is `outputs/taco_maskrcnn/highres_finetune/augmentation/augmented_finetune_epoch_1.pth`.

The training and evaluation workflow is documented in the [Colab notebook](Environmental%20Litter%20and%20Waste%20Overflow%20Assessment.ipynb). The snippet below shows the RTrees training configuration used by the notebook:

```python
random_forest_texture = cv2.ml.RTrees_create()
random_forest_texture.setMaxDepth(18)
random_forest_texture.setMinSampleCount(10)
random_forest_texture.setTermCriteria(
    (cv2.TERM_CRITERIA_MAX_ITER, 100, 0)
)
random_forest_texture.train(
    X_train_texture, cv2.ml.ROW_SAMPLE, y_train_texture
)
```

### Evaluation

Binary segmentation is evaluated with Intersection over Union (IoU), Dice, precision, and recall. Coverage estimation uses mean absolute error (MAE) in percentage points. TACO instance segmentation is evaluated with bounding-box and mask average precision (AP). StreetView test evaluation uses ground-truth container boxes expanded by 50% per side; those boxes are not available for arbitrary app uploads.

## Experiments and Results

| Model / checkpoint | Test set | Results |
|---|---:|---|
| BeachLitter color-and-texture RTrees | 700 images | IoU 0.0423; Dice 0.0811; precision 0.0695; recall 0.0974; coverage MAE 1.6292 percentage points |
| StreetView original pilot RTrees | 65 images | IoU 0.0375; Dice 0.0723; precision 0.0442; recall 0.1989; ROI coverage MAE 2.4201 percentage points |
| StreetView expanded RTrees | 65 images | IoU 0.0338; Dice 0.0654; precision 0.0385; recall 0.2175; ROI coverage MAE 3.2067 percentage points |
| TACO Mask R-CNN | 209 images | Box AP 13.06%; box AP50 18.52%; mask AP 11.95%; mask AP50 17.79% |

The expanded StreetView checkpoint was tested once using the fixed validation-selected threshold and has not been tuned on the test split. The original pilot remains the better StreetView candidate on IoU, Dice, precision, and coverage MAE. The app currently loads the expanded checkpoint so it can be tried; this does not change the report's model selection or make the two checkpoints' results interchangeable.

## Discussion

- **Strengths:** Separate pipelines match each dataset's labels and objective. The RTrees models are relatively lightweight and can run on CPU; the app makes masks and coverage estimates visible.
- **Limitations:** BeachLitter and StreetView segmentation scores are weak, and TACO AP is modest. Similar colors, shadows, small objects, occlusion, and dataset-specific scenes can produce missed detections or false positives.
- **StreetView ROI:** The app does not detect containers. Users must select an ROI; predictions from that user-defined region are not directly comparable to test results computed with annotated container boxes.
- **Coverage interpretation:** Coverage is a fraction of image pixels, not physical area, mass, or verified container fullness.
- **Test-set discipline:** Test splits have already been used for final evaluation. Do not tune thresholds or model settings against these results.

## Ethical Considerations

The datasets may not represent every location, lighting condition, or waste type; representativeness and fairness were not measured in this project. Follow each dataset's access and license terms, and take care when sharing images that may include identifiable people or locations. The app processes uploads for inference and does not save them, but its predictions are experimental and should not be used as the sole basis for sanitation, enforcement, or resource-allocation decisions.

## Conclusion

The project produced three dataset-specific litter-assessment workflows and a local inference app. The results show that these checkpoints are useful as a study prototype but are not yet reliable operational detectors. Future work should improve annotation coverage and model performance, test generalization on independently collected scenes, and add a container detector or more guided ROI interaction for StreetView.

## Installation and Use

### macOS

Python 3.12 is recommended for the dependencies in this project. From the repository's `final-project` directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

Keep the terminal open and open the **Local URL** printed by Streamlit, usually `http://localhost:8501`. If `python3.12` is not installed, install it with `brew install python@3.12`. A global Python 3.14 installation can remain unchanged; use the Python 3.12 virtual environment for this app.

### Windows PowerShell

From `final-project`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r app\requirements.txt
python -m streamlit run app\app.py
```

### Model Artifacts

Download model files from the project's Google Drive outputs and place them in `final-project/app/models/`:

| Workflow | Expected filename |
|---|---|
| BeachLitter | `beachlitter_random_forest_texture.xml` |
| StreetView-Waste | `streetview_waste_overflow_rtrees_expanded.xml` |
| TACO | `augmented_finetune_epoch_1.pth` |

Model files and datasets are not included in Git and are ignored by `.gitignore`. The app can open without them, but a workflow cannot run inference until its model file is present. For StreetView, set the ROI sliders to the area to analyze. For a lightweight check of the inference helpers, run from `final-project`:

```bash
python -m unittest discover -s tests -v
```

## References

1. “BeachLitter Dataset v2022 – Litter Assessment.” SEANOE. [https://doi.org/10.17882/85472](https://doi.org/10.17882/85472)
2. StreetView-Waste project. “Waste-Container Overflow Assessment.” [https://streetview-waste.di.ubi.pt/](https://streetview-waste.di.ubi.pt/)
3. Proença, P. F. and Simões, P. “TACO: Trash Annotations in Context for Litter Detection.” arXiv:2003.06975, 2020. [Paper](https://arxiv.org/abs/2003.06975) · [Dataset repository](https://github.com/pedropro/TACO) · [Zenodo](https://zenodo.org/records/3587843)
4. He, K., Gkioxari, G., Dollár, P., and Girshick, R. “Mask R-CNN.” *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2017. [https://arxiv.org/abs/1703.06870](https://arxiv.org/abs/1703.06870)
5. OpenCV. “cv::ml::RTrees Class Reference.” [https://docs.opencv.org/4.x/d0/d65/classcv_1_1ml_1_1RTrees.html](https://docs.opencv.org/4.x/d0/d65/classcv_1_1ml_1_1RTrees.html)


## Video Presentation
- Presentation: https://youtu.be/2o94jOJzIac
- App Demo: https://youtu.be/emScxw96YH0
