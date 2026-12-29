# HaulSight results
Every table below is copied from the files in [results/](results/), which the scripts write. Runs: 14 and 15 December 2026, with re-measurements on 20 to 23 December 2026 where marked (files in [results/trust/](results/trust/)).

| Setting | Value |
|---|---|
| Data | Fishnet v1.0.0 subset: 8,000 train, 1,500 validation, 1,500 test images (CC BY-SA 4.0) |
| Model | YOLO26n from COCO weights, 30 epochs, 640 px, batch 16, seed 0. Best epoch by validation: 25 |
| Hardware | Intel Core i9-12900H laptop CPU for all speed tests, RTX 3060 Laptop GPU for training |
| Software | Python 3.12.3, PyTorch 2.14.1, Ultralytics 8.4.237, OpenVINO 2026.5.1, NNCF 3.5.0, ONNX Runtime 1.32.0 |

## 1. Test accuracy, and cameras seen against never seen
| Test images              |   Images |   Cameras |   Precision |   Recall |   mAP50 |   mAP50-95 |   Human mAP50-95 |   Fish classes mAP50-95 |
|:-------------------------|---------:|----------:|------------:|---------:|--------:|-----------:|-----------------:|------------------------:|
| All test images          |     1500 |        62 |       0.622 |    0.386 |   0.438 |      0.273 |            0.448 |                   0.244 |
| Cameras seen in training |      872 |        35 |       0.674 |    0.453 |   0.518 |      0.328 |            0.552 |                   0.291 |
| Cameras never seen       |      628 |        27 |       0.515 |    0.314 |   0.348 |      0.218 |            0.341 |                   0.197 |

"Seen" means other images from that camera were in the training images. The test images themselves are always new to the model.

### Missed or misnamed?
INT8 model, confidence 0.25. A label counts as found when a predicted fish box of any species overlaps it by at least 50%.

| Cameras          |   Images |   Labelled fish | Found   | Right species, of those found   | Found with the right species   | Predictions with no matching label   |
|:-----------------|---------:|----------------:|:--------|:--------------------------------|:-------------------------------|:-------------------------------------|
| seen in training |      872 |            1324 | 59.6%   | 80.5%                           | 48.0%                          | 20.5%                                |
| never seen       |      628 |             854 | 57.0%   | 60.2%                           | 34.3%                          | 29.1%                                |

*Corrected on 29 December 2026: "found with the right species" on seen cameras was 42.2% and is now 48.0%, mainly because the older script counted 136 repeated labels as missed fish and left out 89 fish labelled "Unknown". The trained model did not change, but the new figures use a different compressed copy of it, which gives slightly different predictions. Source: [results/trust/fish_outcomes_int8.json](results/trust/fish_outcomes_int8.json).*

## 2. Test accuracy by class
| Class          |   Test boxes |   Precision |   Recall |   AP50 |   AP50-95 |
|:---------------|-------------:|------------:|---------:|-------:|----------:|
| Human          |         4020 |       0.839 |    0.617 |  0.717 |     0.448 |
| Albacore       |          817 |       0.707 |    0.524 |  0.595 |     0.336 |
| Yellowfin tuna |          825 |       0.672 |    0.333 |  0.464 |     0.245 |
| Opah           |           27 |       0.945 |    0.63  |  0.711 |     0.543 |
| Bigeye tuna    |          113 |       0.253 |    0.204 |  0.166 |     0.098 |
| Mahi mahi      |           55 |       0.332 |    0.127 |  0.11  |     0.065 |
| OTHER          |          341 |       0.605 |    0.27  |  0.302 |     0.178 |

![Confusion matrix](results/test_confusion.png)
![Precision and recall curves](results/test_pr_curve.png)

## 3. FP32 against INT8: size and accuracy
Validation images, 640 px, CPU, default threads. "Whole call" includes reading and resizing the image. "Model only" is the network by itself. Times are the median of five alternating passes over 100 images.

The whole call is 1.7 times faster with INT8 (30.8 to 17.9 ms) and the model alone is 2.3 times faster (21.8 to 9.6 ms), because reading and resizing the image takes the same time either way. These runs use OpenVINO's default number of threads. The next table limits the threads, so its times are longer, but the speed-up is about the same.

| Model         |   Size (MB) |   mAP50 |   mAP50-95 |   Whole call (ms) | Whole call, fastest to slowest pass   |   Model only (ms) | Model only, fastest to slowest pass   |
|:--------------|------------:|--------:|-----------:|------------------:|:--------------------------------------|------------------:|:--------------------------------------|
| PyTorch FP32  |         5.4 |   0.441 |      0.282 |              46.6 | 40.8 to 49.6                          |              37.9 | 31.9 to 39.9                          |
| ONNX FP32     |         9.9 |   0.441 |      0.282 |              31.8 | 27.6 to 33.7                          |              20.8 | 17.6 to 21.4                          |
| OpenVINO FP32 |        10   |   0.441 |      0.282 |              30.8 | 26.8 to 31.9                          |              21.8 | 18.8 to 23.7                          |
| OpenVINO INT8 |         3.3 |   0.432 |      0.276 |              17.9 | 16.6 to 19.0                          |               9.6 | 8.7 to 11.3                           |

| Class          |   Val boxes |   PyTorch FP32 mAP50-95 |   OpenVINO INT8 mAP50-95 |
|:---------------|------------:|------------------------:|-------------------------:|
| Human          |        3680 |                   0.479 |                    0.464 |
| Albacore       |         870 |                   0.279 |                    0.276 |
| Yellowfin tuna |         651 |                   0.276 |                    0.275 |
| Opah           |          27 |                   0.488 |                    0.463 |
| Bigeye tuna    |         110 |                   0.151 |                    0.142 |
| Mahi mahi      |          27 |                   0.14  |                    0.15  |
| OTHER          |         424 |                   0.161 |                    0.16  |

## 4. Edge benchmark
Earlier validation run: validation images, OpenVINO on a laptop CPU. Time is the model alone: the median of 100 images, then the median of five runs, each in a new process. INT8 models were exported and calibrated separately from section 3.

|   Input | Model   |   Size (MB) |   mAP50 |   mAP50-95 |   ms, 1 thread |   ms, 2 threads |   ms, 4 threads |   Peak memory (MB) |
|--------:|:--------|------------:|--------:|-----------:|---------------:|----------------:|----------------:|-------------------:|
|     640 | FP32    |        10   |   0.441 |      0.282 |           75.6 |            41.6 |            26.1 |                171 |
|     640 | INT8    |         3.3 |   0.435 |      0.276 |           31.1 |            18.4 |            12.1 |                163 |
|     480 | FP32    |        10   |   0.432 |      0.271 |           39.6 |            22.4 |            13.7 |                156 |
|     480 | INT8    |         3.3 |   0.428 |      0.263 |           17.1 |            10.4 |             7.4 |                155 |
|     320 | FP32    |        10   |   0.381 |      0.211 |           18.3 |            11.1 |             7.6 |                146 |
|     320 | INT8    |         3.3 |   0.375 |      0.206 |            8.9 |             6.1 |             4.5 |                147 |

![Speed against accuracy at three input sizes](results/edge_benchmark.png)

**Final timing (29 December 2026).** All four rows come from one run of one script ([final_timing.py](haulsight/trust/final_timing.py), [final_timing.json](results/trust/final_timing.json)):

| Where | Model | Model only (ms) | Whole step (ms) | Slowest 5% (ms) | Peak memory (MB) |
|:---|:---|---:|---:|---:|---:|
| Laptop, 1 thread | Original (FP32) | 62.7 (60.6 to 66.8) | 71.6 (69.1 to 75.1) | 75.3 | 173 |
| Laptop, 1 thread | Compressed (INT8) | 28.3 (27.8 to 29.5) | 36.8 (36.1 to 39.1) | 39.5 | 165 |
| Docker, 1 CPU and 1 GB | Original (FP32) | 61.3 (60.0 to 62.9) | 67.4 (66.0 to 69.4) | 71.3 (69.2 to 99.5) | 215 |
| Docker, 1 CPU and 1 GB | Compressed (INT8) | 28.1 (27.8 to 29.0) | 34.0 (33.5 to 35.5) | 36.6 | 207 |

Each value is the median of 10 fresh processes, each on the same 100 validation images at 640 px on one thread, with the lowest and highest run in brackets. *Whole step* decodes and resizes the image, runs the model and sorts the results; reading the file is not timed. *Slowest 5%* is the 95th percentile of the whole step, with its range where the highest run is more than 25% above the lowest. Peak memory is the whole process, measured the same way in every row. For the model alone INT8 is about 2.2 times faster on the laptop and 2.1 times in Docker; for the whole step it is about 1.9 and 1.9 times (rounded down). The Docker limits are emulated (`--cpus=1 --memory=1g --memory-swap=1g`, no network) on the same Intel Core i9-12900H. All tests ran on a laptop, not on a small device or a vessel. This run replaces the timings of 20 and 23 December, whose files are kept.

On the test images INT8 loses up to 0.013 mAP50 against the FP32 export: 0.521 to 0.508 on cameras seen in training, 0.340 to 0.340 (a loss of less than 0.0001) on new cameras. The first table in this section is the earlier run on the validation images; its 640 px figures (75.6 to 31.1 ms, 2.4 times faster, 0.006 less mAP50) did not reproduce exactly. In that earlier run, INT8 at 480 px was 4.4 times faster than FP32 at 640 px for 0.013 less. This is still a laptop CPU, so the table shows how speed scales, not the speed of a vessel device. These INT8 models were calibrated separately from the one above, so their accuracy differs slightly. Peak memory is the whole process, including Python. The fastest and slowest runs are in [edge_benchmark_repeats.csv](results/edge_benchmark_repeats.csv).

### Emulated edge limits
The INT8 model in a Docker container with no swap and no network. Medians of five container runs of 100 images each, and the highest peak memory of the five.

The 1 CPU, 1 GB row at 640 px was measured again in the final timing above. This is the earlier run of 14 and 15 December 2026, with other input sizes and limits, which were not re-measured:

| Emulated limit   |   Input |   Model ms |   Decode, resize and model ms |   95th percentile ms | Fastest to slowest run, model ms   |   Peak memory (MB) |
|:-----------------|--------:|-----------:|------------------------------:|---------------------:|:-----------------------------------|-------------------:|
| 1 CPU, 1 GB      |     640 |       32.4 |                          38.6 |                 44.4 | 28.9 to 42.5                       |                205 |
| 1 CPU, 1 GB      |     480 |       18.2 |                          24.4 |                 28.4 | 15.7 to 20.5                       |                188 |
| 1 CPU, 1 GB      |     320 |        8.3 |                          13.8 |                 17.6 | 7.5 to 9.0                         |                182 |
| 2 CPUs, 2 GB     |     640 |       20.3 |                          27.3 |                 34.8 | 16.3 to 21.2                       |                205 |
| 2 CPUs, 2 GB     |     480 |       10.8 |                          17.1 |                 19.6 | 9.2 to 12.5                        |                189 |
| 2 CPUs, 2 GB     |     320 |        5.4 |                          10.9 |                 12.5 | 4.5 to 5.8                         |                181 |

The caps limit how much CPU time and memory the container may use. They do not slow the processor, so each core is still a fast laptop core. This shows that the model fits a small budget. It is not a measurement of any edge device.

## 5. Event pipeline
One clip, with a simulated haul window from 2 s to 12 s.
```json
{
  "vessel_id": "DEMO-VESSEL",
  "source_video": "clip_seq4691.mp4",
  "haul_window_s": [
    2.0,
    12.0
  ],
  "catch_counts": {
    "Bigeye tuna": 1,
    "Albacore": 2
  },
  "items_for_review": [
    {
      "track": 3,
      "label": "Bigeye tuna",
      "mean_conf": 0.4,
      "label_agreement": 0.53,
      "t_start": 2.0,
      "t_end": 12.0,
      "why": [
        "low confidence",
        "species uncertain across frames"
      ]
    }
  ],
  "people_blurred_detections": 81,
  "model": "best_int8_openvino_model",
  "device": "cpu"
}
```
```json
{
  "frames_total": 68,
  "frames_processed": 51,
  "compute_saved_pct": 25.0,
  "avg_fps_processed": 6.9,
  "video_size_mb": 3.83,
  "event_record_kb": 0.58,
  "payload_reduction_x": 6619
}
```
`compute_saved_pct` follows directly from the chosen haul window. `payload_reduction_x` compares the JSON record with this clip's MP4 file, so it depends on how the clip was encoded.

## 6. Crew blur
Single test images, without holding the blur over time. A person counts as covered when at least 80% of their box is blurred, and a fish as hidden when at least 50% of its box is.

|   Blur confidence | People covered   | Fish hidden by the blur   | Image area blurred   |
|------------------:|:-----------------|:--------------------------|:---------------------|
|              0.05 | 82.7%            | 30.3%                     | 17.6%                |
|              0.1  | 79.1%            | 27.0%                     | 16.3%                |
|              0.25 | 73.1%            | 23.8%                     | 14.5%                |
|              0.4  | 66.4%            | 20.7%                     | 13.1%                |

## 7. Adapting to new cameras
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

![Recovery on new cameras](results/adaptation.png)

About 200 labelled frames, spread over 23 new cameras, raise mAP50 on new cameras from 0.278 to 0.459 (the test frames cover those 23 and 3 more that had no frames to give). Even 50 frames, about two per camera, give 0.364. The cost is forgetting: accuracy on the original cameras falls from 0.518 to 0.458. Adding 400 old training images to the fine-tuning did not give a better balance than a lower learning rate in the tuning runs.

Whole sequences go either to fine-tuning or to testing, near-duplicate test frames are dropped, and the fine-tuning setting was chosen on a separate group of cameras. The starting score is lower than the 0.348 above because these are different test frames, with more per sequence and no opah. Fine-tuning and test frames come from the same cameras, and may come from the same trips, so this does not show accuracy on later trips.

## 8. Choosing frames by uncertainty
Choosing frames by low model confidence did not beat random choice when labels were scarce. With 50 frames it scored 0.314 mAP50 against 0.364 for random, and lost in all three runs. With 100 frames the two were close (0.400 against 0.411), and with 200 frames uncertainty sampling was slightly ahead (0.473 against 0.459, ahead in two of three runs), a gap within the run-to-run spread. Low-confidence frames came from fewer cameras, but keeping the same number of frames per camera as the random draw did not help either. A likely reason is that the least confident frames are the hardest and least typical ones, which teach little when there are very few of them.

Both methods chose from the same shuffled list of candidates in each run, and used the same fine-tuning setting, seeds and 1,714 test frames. The selection rule was fixed before any score was seen. Repeating one random run gave exactly the same score.

No fine-tuning: 0.278 on new cameras, 0.518 on seen cameras. Same test frames, setting and seeds as the random runs.

| Labelled frames   | Chosen by           | New cameras mAP50   | Range over 3 runs   | Against random   | Each run against random   | Fish classes only   | Seen cameras mAP50   |
|:------------------|:--------------------|:--------------------|:--------------------|:-----------------|:--------------------------|:--------------------|:---------------------|
| 50                | random              | 0.364               | 0.344 to 0.385      |                  |                           | 0.290               | 0.502                |
| 50                | uncertain           | 0.314               | 0.293 to 0.325      | -0.050           | -0.039, -0.018, -0.092    | 0.247               | 0.459                |
| 50                | uncertain, balanced | 0.340               | 0.334 to 0.347      | -0.024           | -0.016, -0.010, -0.045    | 0.265               | 0.475                |
| 100               | random              | 0.411               | 0.394 to 0.424      |                  |                           | 0.337               | 0.482                |
| 100               | uncertain           | 0.400               | 0.391 to 0.409      | -0.012           | -0.033, +0.015, -0.017    | 0.326               | 0.458                |
| 100               | uncertain, balanced | 0.390               | 0.388 to 0.393      | -0.021           | -0.035, -0.006, -0.023    | 0.312               | 0.455                |
| 200               | random              | 0.459               | 0.445 to 0.477      |                  |                           | 0.386               | 0.458                |
| 200               | uncertain           | 0.473               | 0.466 to 0.480      | +0.013           | -0.010, +0.027, +0.024    | 0.402               | 0.448                |
| 200               | uncertain, balanced | 0.452               | 0.446 to 0.463      | -0.007           | -0.031, +0.003, +0.007    | 0.378               | 0.451                |

AP50 per class on the new cameras (mean of 3 runs):

| Labelled frames   | Chosen by           | Human   | Albacore   | Yellowfin tuna   | Bigeye tuna   | Mahi mahi   | OTHER   |
|:------------------|:--------------------|:--------|:-----------|:-----------------|:--------------|:------------|:--------|
| 50                | random              | 0.735   | 0.544      | 0.554            | 0.084         | 0.189       | 0.077   |
| 50                | uncertain           | 0.648   | 0.525      | 0.434            | 0.128         | 0.113       | 0.038   |
| 50                | uncertain, balanced | 0.716   | 0.480      | 0.520            | 0.063         | 0.172       | 0.092   |
| 100               | random              | 0.780   | 0.572      | 0.602            | 0.153         | 0.263       | 0.097   |
| 100               | uncertain           | 0.768   | 0.605      | 0.597            | 0.188         | 0.162       | 0.078   |
| 100               | uncertain, balanced | 0.780   | 0.577      | 0.596            | 0.123         | 0.191       | 0.072   |
| 200               | random              | 0.825   | 0.642      | 0.658            | 0.195         | 0.328       | 0.106   |
| 200               | uncertain           | 0.826   | 0.694      | 0.669            | 0.239         | 0.276       | 0.131   |
| 200               | uncertain, balanced | 0.822   | 0.641      | 0.655            | 0.220         | 0.261       | 0.115   |

What each method chose (mean of 3 runs):

| Frames   | Chosen by           | Mean confidence   | Cameras   | Share from the largest camera   | Labelled fish per frame   | Frames without a labelled fish   | Shared with the random draw   |
|:---------|:--------------------|:------------------|:----------|:--------------------------------|:--------------------------|:---------------------------------|:------------------------------|
| 50       | random              | 0.387             | 23.0      | 6%                              | 1.04                      | 15%                              | 100%                          |
| 50       | uncertain           | 0.122             | 17.0      | 23%                             | 1.14                      | 12%                              | 17%                           |
| 50       | uncertain, balanced | 0.175             | 23.0      | 6%                              | 0.99                      | 12%                              | 25%                           |
| 100      | random              | 0.378             | 23.0      | 5%                              | 1.04                      | 14%                              | 100%                          |
| 100      | uncertain           | 0.167             | 19.7      | 14%                             | 1.11                      | 12%                              | 26%                           |
| 100      | uncertain, balanced | 0.217             | 23.0      | 5%                              | 0.96                      | 17%                              | 39%                           |
| 200      | random              | 0.382             | 23.0      | 6%                              | 1.07                      | 10%                              | 100%                          |
| 200      | uncertain           | 0.223             | 22.0      | 18%                             | 1.14                      | 9%                               | 41%                           |
| 200      | uncertain, balanced | 0.274             | 23.0      | 6%                              | 1.03                      | 12%                              | 57%                           |

Repeat of one random run (200 frames, run 0): 0.4765, against 0.4765 the first time.

![Choosing which frames to label](results/active_learning.png)
