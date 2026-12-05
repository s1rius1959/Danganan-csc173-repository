
# CSC173 Deep Computer Vision Project Proposal
**Student:** Kilmer Douglas Bernardo A. Danganan, 2023-1721  
**Date:** 12/04/26

## 1. Project Title 
Environmental Litter and Waste Overflow Assessment

## 2. Problem Statement
Improper waste disposal and unmanaged waste accumulation are environmental concerns in public spaces and urban environments. Litter scattered across outdoor areas and waste accumulating around overflowing containers can negatively affect environmental cleanliness and sanitation. Monitoring these conditions through manual inspection can be time-consuming, creating an opportunity for image-based assessment. This project will investigate whether Computer Vision techniques can segment and quantify visible waste in photographs, focusing on outdoor litter and waste overflow around containers. The study will use public datasets and evaluate the results against their existing segmentation annotations.

## 3. Objectives
- Develop the outdoor litter assessment module to segment visible artificial litter in outdoor photographs.
- Estimate litter coverage as a percentage of the analyzed image area and visualize its spatial distribution using a heatmap.
- Develop the waste-container overflow assessment module to segment visible waste overflow around waste containers.
- Estimate the proportion of the defined analysis region occupied by visible overflow waste.
- Implement and compare selected traditional image-processing approaches for the two assessment tasks.
- Evaluate segmentation performance against the ground-truth masks provided by the datasets using Intersection over Union (IoU), Dice coefficient, precision, and recall.
- Evaluate coverage estimation using absolute coverage percentage error and Mean Absolute Error (MAE).
- Integrate both modules into a web-based application that allows users to upload an image, select an analysis module, and view the resulting visualizations and measurements.

## 4. Dataset Plan

### TACO (Trash Annotations in Context)
- Source: (https://github.com/pedropro/TACO and https://zenodo.org/records/3587843)
- Dataset Size: Approximately 1,500 images with 4,784 annotated litter instances in the commonly cited release.
- Classes: 60 detailed litter categories organized under 28 supercategories. Examples include cigarette, plastic film, clear plastic bottle, plastic bottle cap, plastic wrapper, drink can, plastic straw, disposable plastic cup, glass bottle, paper cup, cardboard/carton, aluminium foil, garbage bag, food waste, and unlabeled litter.
- Acquisition: Obtain the images and annotation files from the official repository or Zenodo record. Confirm the downloaded archive version and license before use.
Supplementary candidate: BeachLitter Dataset v2022

### Beachlitter Dataset v2022 - Litter Assessment
- Source: Beachlitter Dataset v2022 - Litter Assessment (https://doi.org/10.17882/85472) 
- Dataset Size: 3,500 original beach photographs and 3,500 corresponding pixel-level annotated segmentation masks.
- Classes: Eight semantic classes, including artificial litter, natural litter, sandy beach, sea, sky, living, non-living, and background.
- Acquisition: official SEANOE repository

### StreetView-Waste — Waste-Container Overflow Assessment
- Source: StreetView-Waste — Waste-Container Overflow Assessment (https://streetview-waste.di.ubi.pt/)
- Dataset Size: The full dataset contains 36,478 images. Its published resources include waste-container annotations and an overflow-segmentation benchmark with annotated waste regions.
- Classes: Visible waste overflow segmentation masks. Container annotations may be used to help define or inspect the relevant analysis region.
- Acquisition: Obtain the dataset and annotation files through the official project website, subject to its access and license conditions.

### Alternative Candidate for StreetView-Waste
- Source: Garbage Bin Overflow Images (https://huggingface.co/datasets/Akhila-9849/Garbage_Bin_overflow_images)
- Dataset Size: 1,974 images (approximately 112 MB in the listed Hugging Face version).
- Classes: The dataset is described as a collection of overflowing-garbage-bin images. The listed release is an image-folder dataset and does not document a confirmed set of object or pixel-level segmentation classes. For this project, the intended binary target will be overflowing garbage bin / not overflowing garbage bin for image-level grouping, with visible overflow waste as the pixel-level segmentation target.
- Acquisition: Obtain the dataset through its official Hugging Face repository

### Supplementary Candidate for StreetView-Waste
- Source: GarbageOverflow (https://huggingface.co/datasets/junaidfayazlone/GarbageOverflow)
- Dataset Size: Approximately 6,650 records in the published dataset collection; the Hugging Face viewer lists a training split of approximately 6,220 records.
- Classes: The visible annotation label is garbage container overflow (one target category in the displayed examples).
- Acquisition: Obtain the dataset and its associated bounding-box annotation files through its official Hugging Face repository


## 5. Technical Approach
- Architecture sketch: This project will implement a two-branch traditional computer vision architecture consisting of an Outdoor Litter Assessment module and a Waste-Container Overflow Assessment module. Both modules will receive uploaded images and perform preprocessing, segmentation, and waste coverage estimation. Their results will be presented through a unified web application.
- Model: OpenCV-based Traditional Computer Vision Image Segmentation Pipeline
- Framework: Python will serve as the primary programming language. OpenCV will handle image processing and segmentation, NumPy will support pixel-level calculations, and Matplotlib will be used for visualization. Streamlit will be used to develop the interactive web application.
- Hardware: Google Colab

## 6. Expected Challenges & Mitigations
| Expected Challenge | Mitigation |
|---|---|
| Litter may have colors similar to sand, rocks, vegetation, or other background elements. | Test different color spaces and thresholding strategies; compare results against ground-truth masks and document failure cases. |
| Lighting, shadows, reflections, and image quality may affect segmentation. | Apply consistent preprocessing and evaluate performance across varied image conditions. |
| Small litter objects may be removed during noise filtering. | Experiment with morphological kernel sizes and minimum contour-area thresholds to avoid removing valid small objects. |
| Outdoor-litter and overflow datasets use different annotation formats and represent different environments. | Build separate dataset-preparation and evaluation pipelines for each assessment task, and convert annotations into task-specific binary masks. |
| Automatic identification of the container and its surrounding analysis region may be difficult using traditional Computer Vision alone. | Provide a user-adjustable region of interest in the application if automatic localization is unreliable; use available container annotations only where the chosen dataset supplies them. |
| A selected overflow dataset may provide image labels or bounding boxes instead of pixel-level segmentation masks, and StreetView-Waste currently prompts for sign-in. | Verify access and annotation formats before committing to a dataset; manually annotate a manageable overflow subset with binary masks if pixel-level masks are unavailable, and keep StreetView-Waste as an optional source if access is granted. |
| The full datasets may be too large to process within the project timeframe. | Select a documented, manageable subset for development and testing while preserving a separate test subset. |
| Thresholds tuned on one set of images may not generalize to unseen images. | Separate development and test data, tune parameters only on development images, and report test performance without further tuning. |
| Image-space coverage may be mistaken for real-world waste quantity. | Clearly label results as image-space coverage and avoid claims about physical area, mass, or exact container fill level. |