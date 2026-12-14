# Litter & Waste Overflow App (Streamlit)

```
pip install -r requirements.txt
streamlit run app.py
```

Copy these files from Google Drive (`CSC173_Final_Project/outputs/`) into `app/models/`:

| Workflow | File |
|---|---|
| BeachLitter | `beachlitter_random_forest_texture.xml` |
| StreetView Overflow | `streetview_waste_overflow_rtrees.xml` (your selected pilot model; rename it to this) |
| TACO | `augmented_finetune_epoch_1.pth` (in `taco_maskrcnn/highres_finetune/augmentation/`) |

Don't commit model files to GitHub. The StreetView workflow needs a user-chosen container ROI (sliders), since no container detector exists.
