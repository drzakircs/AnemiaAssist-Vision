# AnemiaAssist Vision | RBC binary segmentation baseline

**Research only. No diagnosis, clinical deployment, or patient-data upload.**

Tiny U-Net is an original supervised baseline: two reductions, width 8/16/32, nearest-neighbor decoder upsampling, skip connections, and one foreground logit. It has 29,761 parameters (~116 KiB of 32-bit parameter values, excluding graph/runtime). Input is a fixed [1,3,256,256] RGB tile, channels first, divided by 255; output is [1,1,256,256] logits. Foreground uses logit >= 0 (probability 0.5). Use native-resolution overlapping tiles, not a whole smear squeezed to a square. Any demo must disclose its border/padding/stitching method and verify that it matches research evaluation.

## Data and split

Use the approved public [AneRBC v1 dataset](https://doi.org/10.17632/hms3sjzt7f.1), cited as CC BY 4.0 on its deposit page. Do not commit the cases or CBC reports; retain data outside the repo. Only copy author-approved, de-identified image/mask pairs into local scratch for fitting. The intake manifest requires relative files, verified corresponding binary RBC foreground masks (pixel values 0/255), SHA-256 file digests, a source DOI, and stable opaque group and parent-image keys. Derive group from verified donor or slide origin; if unavailable, parent-image grouping is the minimum and must not be called patient-disjoint. Split before cropping; freeze and audit near duplicates, conversion of reference masks, and independent test membership. Manifest paths stay local. Parent-image and exact image digest splits are checked by the script. Reconcile grouping against the original acquisition mapping, not file-name conventions alone.

```bash
python -m pip install -r requirements.txt
python vision.py smoke
python vision.py train manifest.csv private-output --epochs 10
python vision.py evaluate manifest.csv private-output/tiny_unet.pt
python -m pip install -r requirements-export.txt
python vision.py export private-output/tiny_unet.pt private-output/tiny_unet.onnx
```

The smoke path generates artificial scenes and removes them when finished. Its outputs are never AneRBC results. The trainer selects checkpoints only on validation tile Dice and fits no test inputs. Evaluation emits descriptive tile Dice/IoU; aggregate metrics by original image/patient and independently inspect full-image seam/boundary performance before any research claim. Export performs ONNX CPU numerical parity; separately verify endpoint latency and masks with the actual browser build. Run Tiny U-Net and SegFormer-B0 on identical splits for automatic mode. Compare click-assisted MobileSAM separately with prespecified user prompts and prompt time.

Official source: [AneRBC article](https://doi.org/10.1093/database/baae120).

Example manifest header (no patient data):
```csv
image,mask,group_id,parent_image_id,split,image_sha256,mask_sha256,source_doi
```
