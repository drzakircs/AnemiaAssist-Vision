# AnemiaAssist Vision

Private research prototype for **red blood cell (RBC) segmentation**. Not a diagnostic tool. No patient uploads, treatment advice, or anemia verdicts.

## Data and reproducibility
- Dataset: [AneRBC-I, Mendeley Data v1](https://data.mendeley.com/datasets/hms3sjzt7f/1), DOI `10.17632/hms3sjzt7f.1`, listed as CC BY 4.0.
- Paper: [Shahzad et al., Database (2024)](https://doi.org/10.1093/database/baae120).
- Do not commit the images, masks, clinical reports, or private source records. Fetch public assets from the publisher into a local ignored directory.
- Use binary RBC masks only. Validate pairing and mask values. Split by verified patient or specimen groups before making tiles. Patches from an original stay together. If the release only supplies original-image IDs, call the split original-image-disjoint, not patient-disjoint.

## Comparison
Tiny U-Net is the compact baseline. SegFormer-B0 is the automatic transformer candidate. Evaluate MobileSAM separately as prompt-assisted refinement, using a frozen click policy. Do not give the automatic model credit for expert prompts or use the reference mask to generate unreported prompts.

Measure held-out Dice and IoU, boundary fidelity, model size, and browser load/inference time. Preserve native detail using overlapping tiles where necessary. Reserve the frozen test split for a single final comparison; improve variants on validation only.

## Demo
Show the original smear, reference RBC mask, model mask, and a missed/extra overlay on approved samples. Run inference locally in the browser after export and numerical parity checks. No deployment or real-data efficacy is claimed at this stage.

## Status
Repository and model design started. The versioned publication and license are verified. The public file listing exposes both original images and binary masks. The direct downloads returned HTTP 403 in this environment; no original images were retrieved. Browser cross-origin access remains unverified.


## Presentation preview
Open `index.html` in a browser. It runs an explicitly labeled synthetic threshold simulation, not the neural network. It uses no dataset, upload, or remote model calls. Source controls were smoke-tested in JavaScript. No GitHub Pages deployment is enabled yet.

## Reproduce the source check
`pilot-sources.csv` records public file IDs observed in the Mendeley v1 listing. `python fetch_pilot.py` attempts the publisher downloads into ignored local storage. If the publisher returns an access error, stop and use an authorized copy of the matching published PNG pairs.
