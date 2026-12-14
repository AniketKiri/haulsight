# New-camera adaptation

Evaluation: 1714 frames from official test cameras that are not in the training split. The same frames score every row.
Seen cameras: 872 test images from cameras in the training images. Fine-tuning setting, chosen on other cameras: all layers, lr 1e-4.

| Labelled frames | New cameras mAP50 (mean) | Range over 3 draws | Change | New cameras, fish classes only | Seen cameras mAP50 |
|---:|---:|:---:|---:|---:|---:|
| 0 | 0.278 | one model | none | 0.208 | 0.518 |
| 50 | 0.364 | 0.344 to 0.385 | +0.086 | 0.290 | 0.502 |
| 100 | 0.411 | 0.394 to 0.424 | +0.133 | 0.337 | 0.482 |
| 200 | 0.459 | 0.445 to 0.477 | +0.181 | 0.386 | 0.458 |

AP50 per class on the new cameras (mean of the draws):

| Labelled frames | Human | Albacore | Yellowfin tuna | Bigeye tuna | Mahi mahi | OTHER |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.629 | 0.415 | 0.434 | 0.016 | 0.094 | 0.081 |
| 50 | 0.735 | 0.544 | 0.554 | 0.084 | 0.189 | 0.077 |
| 100 | 0.780 | 0.572 | 0.602 | 0.153 | 0.263 | 0.097 |
| 200 | 0.825 | 0.642 | 0.658 | 0.195 | 0.328 | 0.106 |

Settings compared on the 1859 dev-camera frames with 100 labelled frames (mean of 2 draws; no fine-tuning: 0.265 new, 0.518 seen). Settings within 0.01 of the best on new cameras count as tied, and the one that keeps the most accuracy on seen cameras is chosen. This tie-break was added after these runs and before any test-camera run.

| Setting | New cameras mAP50 | Seen cameras mAP50 |
|---|---:|---:|
| all layers, lr 5e-4 | 0.336 | 0.383 |
| all layers, lr 1e-4 (chosen) | 0.333 | 0.482 |
| frozen backbone, lr 5e-4 | 0.323 | 0.433 |
| all layers, lr 5e-4, with replay | 0.328 | 0.452 |
