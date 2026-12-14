# Litter & Waste Overflow App

From the `final-project` directory, install dependencies and launch the app:

```
python -m pip install -r app/requirements.txt
streamlit run app/app.py
```

Copy the model files from Google Drive (`CSC173_Final_Project/outputs/`) into
`final-project/app/models/`:

| Workflow | File |
|---|---|
| BeachLitter | `beachlitter_random_forest_texture.xml` |
| StreetView Overflow | `streetview_waste_overflow_rtrees_expanded.xml` |
| TACO | `augmented_finetune_epoch_1.pth` (in `taco_maskrcnn/highres_finetune/augmentation/`) |

The app uses the expanded StreetView checkpoint. On the 65-image test split it
scored IoU 0.0338, Dice 0.0654, precision 0.0385, recall 0.2175, and ROI coverage
MAE 3.2067 percentage points. The original pilot is a different model and scored
IoU 0.0375, Dice 0.0723, precision 0.0442, recall 0.1989, and coverage MAE 2.4201
percentage points. Do not attribute either model's results to the other.

The StreetView workflow requires a user-selected ROI; the container boxes used
for evaluation are unavailable for arbitrary uploads. Model and dataset artifacts
are ignored by Git and should not be committed.
