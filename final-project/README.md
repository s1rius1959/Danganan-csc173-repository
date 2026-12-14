# Environmental Litter Assessment

A local Streamlit prototype for three independent computer-vision workflows:

- **BeachLitter:** binary artificial-litter segmentation.
- **StreetView-Waste Overflow:** visible overflow segmentation with a user-selected region of interest (ROI).
- **TACO:** instance segmentation across 10 grouped litter classes.

The models and datasets are stored separately in Google Drive and are not committed here. This first app version provides the workflow selector, image upload/preview, model-artifact checks, and a manual StreetView ROI selector. Model inference is not connected yet: the exact feature preprocessing for the two OpenCV classifiers and the TACO checkpoint's inference/class mapping still need to be integrated. The app will not report fabricated predictions.

## Run locally

From PowerShell:

```powershell
cd .\final-project
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The app runs locally at the URL printed by Streamlit, usually `http://localhost:8501`.

## Model paths

By default, the app checks these paths relative to `final-project`:

| Workflow | Environment variable | Default path |
|---|---|---|
| BeachLitter | `BEACHLITTER_MODEL_PATH` | `models/beachlitter_rtrees.yml` |
| StreetView-Waste Overflow | `STREETVIEW_MODEL_PATH` | `models/streetview_overflow_rtrees.yml` |
| TACO | `TACO_MODEL_PATH` | `models/taco_maskrcnn.pth` |

Set an environment variable to an absolute path when the model is elsewhere. For example:

```powershell
$env:TACO_MODEL_PATH = "E:\path\to\augmented_finetune_epoch_1.pth"
```

Large models, datasets, and generated outputs belong outside Git; `models/`, `data/`, and `outputs/` are ignored. The app displays a specific missing-artifact message for the selected workflow.

## Important limitations

- The StreetView validation/test ROI metrics use annotated container boxes. For arbitrary uploads, the ROI must be selected by the user or found by a separate container detector; ground-truth boxes are not available.
- The BeachLitter and StreetView baselines have weak reported segmentation metrics. All results should be presented as experimental prototypes, not reliable production measurements.
- The app does not retrain models. The dataset/model experiments are recorded as complete in `progress.md`; rerun the Colab notebook only if you intend to repeat or change those experiments.
