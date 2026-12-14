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

The notebook saves the BeachLitter model as `outputs/beachlitter_random_forest_texture.xml`, the known StreetView artifact as `outputs/streetview_waste_overflow_rtrees_expanded.xml`, and the selected TACO checkpoint as `outputs/taco_maskrcnn/highres_finetune/augmentation/augmented_finetune_epoch_1.pth`. If the original StreetView pilot model is available separately, point `STREETVIEW_MODEL_PATH` to it to match the pilot selected in the project report; the notebook's expanded-model test performance was not evaluated.

`models/`, `data/`, and `outputs/` are ignored by Git. The app displays a workflow-specific message if its artifact is missing or incompatible.

## Analysis details and limitations

- BeachLitter and StreetView use the notebook's nine pixel features: Lab color, HSV color, local grayscale mean and standard deviation, and gradient magnitude. Both use a default vote threshold of 0.95, selected using validation data; changing it in the app is exploratory.
- StreetView images are resized to 640 x 360, as in training. Choose an ROI manually: evaluation used annotated container boxes expanded by 50%, which are unavailable for arbitrary uploads. The known expanded-model artifact was not evaluated on the test set.
- TACO uses the checkpoint's saved 10-class mapping and an 800-pixel maximum image side. Its app display uses a 0.5 mask cutoff and a configurable detection-score cutoff; these display settings are not new evaluation metrics.
- Coverage is image-space pixel coverage, not physical waste area, mass, or container fill level. Results are experimental prototypes, not production measurements; the reported BeachLitter and TACO metrics are weak/modest.
- The app performs inference only. It does not retrain the models or save uploaded images.
