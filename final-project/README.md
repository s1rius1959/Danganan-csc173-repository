# Environmental Litter Assessment

A local Streamlit app with three independent trained-model workflows:

- **BeachLitter:** binary artificial-litter segmentation using the OpenCV RTrees model.
- **StreetView-Waste Overflow:** overflow segmentation at 640 x 360 with a user-selected region of interest.
- **TACO:** instance segmentation for 10 grouped litter classes using a fine-tuned Mask R-CNN checkpoint.

## Run locally

From PowerShell:

```powershell
cd .\final-project
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r app\requirements.txt
streamlit run app\app.py
```

The app loads model artifacts from `final-project\app\models\`. It performs inference only; it does not retrain models or save uploaded images. The StreetView app currently uses the expanded checkpoint; its metrics are distinct from the original pilot's.

## Model files and evaluation

Download these artifacts from Google Drive into `app\models\`. They are intentionally excluded from Git.

| Workflow | File |
|---|---|
| BeachLitter | `beachlitter_random_forest_texture.xml` |
| StreetView-Waste Overflow | `streetview_waste_overflow_rtrees_expanded.xml` |
| TACO | `augmented_finetune_epoch_1.pth` |

The expanded StreetView model was evaluated once on the 65-image test split at the fixed 0.95 validation threshold and 50%-expanded ground-truth container ROI: IoU 0.0338, Dice 0.0654, precision 0.0385, recall 0.2175, and ROI coverage MAE 3.2067 percentage points. The original pilot scored IoU 0.0375, Dice 0.0723, precision 0.0442, recall 0.1989, and ROI coverage MAE 2.4201 percentage points. These are separate models; the original pilot remains the better candidate on IoU, Dice, precision, and coverage error. Do not tune on the test set.

BeachLitter and StreetView use nine pixel features (Lab, HSV, local grayscale mean and standard deviation, and gradient magnitude). The threshold of 0.95 was selected using validation data; changes in the app are exploratory. StreetView test evaluation used annotated container boxes, which are unavailable for arbitrary uploads, so the app requires a user-selected ROI. TACO uses the checkpoint's saved 10-class mapping and an 800-pixel maximum image side.

Coverage is image-space pixel coverage, not physical waste area, mass, or container fill level. These are experimental prototypes, not production measurements; BeachLitter and TACO test metrics are weak/modest. Do not commit model files or datasets; `.gitignore` excludes models, data, outputs, virtual environments, and Python cache files.
