# Environmental Litter Assessment

A local Streamlit app for analyzing uploaded images with three independent trained-model workflows:

- **BeachLitter:** binary artificial-litter segmentation using the color-and-texture OpenCV RTrees model.
- **StreetView-Waste Overflow:** overflow segmentation using an OpenCV RTrees model at 640 x 360, restricted to a manually selected image region.
- **TACO:** instance segmentation for the 10 grouped litter classes using the fine-tuned Mask R-CNN checkpoint.

## Run locally

From PowerShell:

```powershell
cd .\final-project
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

TACO inference additionally requires compatible PyTorch and Torchvision packages. Install them for your system using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). The app can run BeachLitter and StreetView inference without those optional packages.

## Model files

Download the trained artifacts from Google Drive into the local `final-project\models\` directory. They are intentionally excluded from Git.

| Workflow | Environment variable | Default local path |
|---|---|---|
| BeachLitter | `BEACHLITTER_MODEL_PATH` | `models/beachlitter_random_forest_texture.xml` |
| StreetView-Waste Overflow | `STREETVIEW_MODEL_PATH` | `models/streetview_waste_overflow_rtrees_expanded.xml` |
| TACO | `TACO_MODEL_PATH` | `models/taco_maskrcnn/highres_finetune/augmentation/augmented_finetune_epoch_1.pth` |

Set an environment variable to an absolute path if the artifact is stored elsewhere. For example:

```powershell
$env:TACO_MODEL_PATH = "E:\path\to\augmented_finetune_epoch_1.pth"
```

The notebook saves the BeachLitter model as `outputs/beachlitter_random_forest_texture.xml`, the known StreetView artifact as `outputs/streetview_waste_overflow_rtrees_expanded.xml`, and the selected TACO checkpoint as `outputs/taco_maskrcnn/highres_finetune/augmentation/augmented_finetune_epoch_1.pth`. The expanded StreetView model was evaluated once on the 65-image test split at the fixed 0.95 threshold and 50%-expanded ground-truth container ROI: IoU 0.0338, Dice 0.0654, precision 0.0385, recall 0.2175, and ROI coverage MAE 3.2067 percentage points. The original pilot remains the selected candidate because its IoU, Dice, and precision are higher and its coverage error is lower. The models are distinct; do not attribute one model's metrics to the other.

`models/`, `data/`, and `outputs/` are ignored by Git. The app displays a workflow-specific message if its artifact is missing or incompatible.

## Analysis details and limitations

- BeachLitter and StreetView use the notebook's nine pixel features: Lab color, HSV color, local grayscale mean and standard deviation, and gradient magnitude. Both use a default vote threshold of 0.95, selected using validation data; changing it in the app is exploratory.
- StreetView images are resized to 640 x 360, as in training. The test-set evaluation used annotated container boxes expanded by 50%, which are unavailable for arbitrary uploads; the app therefore requires a user-selected ROI. The expanded model's test results are documented in `progress.md`; do not tune further using that test set.
- TACO uses the checkpoint's saved 10-class mapping and an 800-pixel maximum image side. Its app display uses a 0.5 mask cutoff and a configurable detection-score cutoff; these display settings are not new evaluation metrics.
- Coverage is image-space pixel coverage, not physical waste area, mass, or container fill level. Results are experimental prototypes, not production measurements; the reported BeachLitter and TACO metrics are weak/modest.
- The app performs inference only. It does not retrain the models or save uploaded images.
