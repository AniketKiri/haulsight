# HaulSight
**Catch recognition and catch-event records from fishing-vessel cameras**

An independent proof of concept for automated fisheries monitoring at the edge: from on-board camera footage to a compact, privacy-preserving, reviewable record of a fishing event, using a small model that could suit low-power hardware on a vessel.

> The images are public (Fishnet, CC BY-SA 4.0) and the haul signal is **simulated**. No company data is used, and no affiliation is claimed. Speed was measured on a laptop CPU, not on vessel hardware.

**[Website](https://aniketkiri.github.io/haulsight/)** · **[Technical dashboard](https://aniketkiri.github.io/haulsight/results.html)** · **[Trust Report](https://aniketkiri.github.io/haulsight/trust_report.html)** ([PDF](https://aniketkiri.github.io/haulsight/trust_report.pdf)) · [Technical report (PDF)](report/haulsight_report.pdf) · [Full results](RESULTS.md) · [Notebook](HaulSight.ipynb)

![The detector on a short clip from a camera it never saw in training](results/showcase/clip.gif)

*Fishnet images, CC BY-SA 4.0; people blurred. Predicted boxes and labels from the INT8 model. The camera was not in training. This is an easy case chosen by hand: one fish, in clear view. The clips and example pictures were made with an earlier compressed copy of the same trained model. The test scores and final timings use the current copy. The two give slightly different results. Typical results are in the [Results](#results) section.*

**Motivation.** Electronic monitoring (EM) cameras on fishing vessels produce far more video than human reviewers can watch, and vessels have limited power, compute and satellite bandwidth. This project explores five questions:
1. How fast and small can a catch detector become for edge hardware, and what accuracy does that cost?
2. Can the vessel send a compact event record (counts, uncertain items, timings) instead of raw video?
3. How many labelled frames does it take to adapt the detector to cameras it has never seen?
4. Does choosing which frames to label, by model uncertainty, beat choosing them at random?
5. Can processing respect crew privacy and focus reviewers only where the model is unsure?

## What it does
**Stage 1: compact detector** (`train.py`, `evaluate.py`, `benchmark.py`, `edge_benchmark.py`, `emulated_edge.py`, `adapt_cameras.py`)
- Trains a YOLO26n detector (2.5M parameters) on 8,000 images from fishing-vessel cameras, with fish species and people.
- Scores it on the official test split, separately for cameras that were and were not in the training images.
- Exports it to ONNX and OpenVINO and applies INT8 post-training quantisation, calibrated on training images only.
- Measures size, accuracy and CPU speed, including with 1, 2 and 4 threads and with smaller inputs, and in a container with capped CPU and memory.
- Tests how accuracy on new cameras recovers after fine-tuning on 50, 100 or 200 labelled frames.

**Stage 2: fishing-event pipeline** (`event_pipeline.py`)
- **Sensor-triggered processing:** runs vision only while gear is being hauled, to save power. The signal comes from a CSV (`t_seconds,hauling`) or a simulated haul window. Only the simulated one has been used here.
- **Track-level counting:** tracks each catch item across frames (ByteTrack) so it is counted once, not once per frame, and the label is decided by vote across frames.
- **Review flags:** marks items with low confidence or with species predictions that flip across frames, so reviewers see only what needs a human.
- **Privacy:** blurs detected people before the review clip is written. It still misses some people (see Results).
- **Compact output:** writes `event.json` (catch counts, items for review, timings) plus a review clip, and reports compute and payload savings against sending the raw video.

## How the labels are prepared
Fishnet is already annotated, so nothing was labelled by hand here. `fishnet_to_yolo.py` converts its boxes into the format YOLO trains on. One real box as an example:

**1. Fishnet gives corner positions in pixels.** (0, 0) is the top-left corner of the image, x runs right and y runs down. This image is 1920 x 1030.
```
Human   x_min=626   x_max=754   y_min=-1   y_max=88

(0,0) ------------- x -------------> 1920
  |          626      754
  |           +--------+  y = -1   (just above the image)
  |           | person |
  |           +--------+  y = 88
  y
  v 1030
```

**2. Clip to the image.** A y of -1 lies outside the image, so it becomes 0. Fishnet v1.0.0 has 2,274 boxes with negative coordinates, and the YOLO loader can reject a whole image because of one label that falls outside it.

**3. Convert corners to a centre and a size, then divide by the image size.**

| | Pixels | Divided by image size |
|---|---|---|
| Centre x | (626 + 754) / 2 = 690 | 690 / 1920 = 0.359375 |
| Centre y | (0 + 88) / 2 = 44 | 44 / 1030 = 0.042718 |
| Width | 754 - 626 = 128 | 128 / 1920 = 0.066667 |
| Height | 88 - 0 = 88 | 88 / 1030 = 0.085437 |

**4. Write one line per object**, in a text file with the same name as the image. The order is class, centre x, centre y, width, height, and class 0 is Human.
```
0 0.359375 0.042718 0.066667 0.085437
```

**Why divide by the image size?** The cameras have different resolutions, and YOLO scales every image to fit 640 x 640, padding the rest so that nothing is stretched. This image shrinks by a factor of 3 to about 640 x 343. The centre is then at 0.359375 x 640 = 230 pixels, which matches 690 / 3. Fractions stay correct at any size, and YOLO adjusts them for the padding.

The script also:
- **Prevents leakage.** Fishnet images come in sequences of near-identical frames. It uses the official train, validation and test splits, and drops training images whose sequence also appears in validation or test.
- **Keeps the common classes.** Human and the five most common fish keep their own class. Rarer species and "Unknown" become OTHER.
- **Ignores labels that are not objects.** "No fish" and "Water" produce no box, and those images stay in as negatives.

## Results
All numbers come from real runs on one laptop (Intel Core i9-12900H, RTX 3060 Laptop GPU for training): the original runs on 14 and 15 December 2026, and re-measurements on 20 to 23 December 2026 of the INT8 speed-up and test-set loss, the emulated-limit timing and the review-routing chart. Re-measured figures are marked; everything else is from the original runs. [RESULTS.md](RESULTS.md) has the full tables and settings.

**Accuracy on 1,500 held-out test images**

| Test images              |   Images |   Cameras |   Precision |   Recall |   mAP50 |   mAP50-95 |   Human mAP50-95 |   Fish classes mAP50-95 |
|:-------------------------|---------:|----------:|------------:|---------:|--------:|-----------:|-----------------:|------------------------:|
| All test images          |     1500 |        62 |       0.622 |    0.386 |   0.438 |      0.273 |            0.448 |                   0.244 |
| Cameras seen in training |      872 |        35 |       0.674 |    0.453 |   0.518 |      0.328 |            0.552 |                   0.291 |
| Cameras never seen       |      628 |        27 |       0.515 |    0.314 |   0.348 |      0.218 |            0.341 |                   0.197 |

Accuracy falls clearly on cameras the model has never seen. That is the case a new vessel would present, so it is the main open problem. The two groups also differ in species and conditions, so the camera may not explain the whole gap.

**Missed or misnamed?** (INT8 model, confidence 0.25)

| Cameras          |   Images |   Labelled fish | Found   | Right species, of those found   | Found with the right species   | Predictions with no matching label   |
|:-----------------|---------:|----------------:|:--------|:--------------------------------|:-------------------------------|:-------------------------------------|
| seen in training |      872 |            1324 | 59.6%   | 80.5%                           | 48.0%                          | 20.5%                                |
| never seen       |      628 |             854 | 57.0%   | 60.2%                           | 34.3%                          | 29.1%                                |

*Corrected on 29 December 2026: "found with the right species" on seen cameras was 42.2% and is now 48.0%, mainly because the older script counted 136 repeated labels as missed fish and left out 89 fish labelled "Unknown". The trained model did not change, but the new figures use a different compressed copy of it, which gives slightly different predictions. Source: [results/trust/fish_outcomes_int8.json](results/trust/fish_outcomes_int8.json).*

On new cameras the model finds fish about as often as on familiar ones. What gets worse is the species name.

![Right, wrong and missed fish on cameras seen and never seen in training](results/showcase/examples.jpg)

*Fishnet images, CC BY-SA 4.0; people blurred. Six test images chosen by hand to show each kind of result, so they do not show how often each one happens.*

![More fish found on cameras never seen in training, several of them misnamed](results/showcase/examples_more.jpg)

*Fishnet images, CC BY-SA 4.0; people blurred. Four more frames from cameras never seen in training, chosen by hand from frames where the model found a fish. It finds the fish but often gives the wrong tuna species.*

**Does it know when it is wrong?** (INT8 model, confidence 0.25, test images; run of 23 December 2026)

![Share of wrong-species and false detections caught when the least confident detections are reviewed first, on cameras seen and never seen in training](results/trust/routing_detection_int8.png)

*Sending the least confident 10% of detections to a reviewer catches 28.5% of wrong-species and false detections on seen cameras and 21.3% on unseen cameras, against 10% for random review. Missed fish are not counted here.*

This review only covers fish the model detected. It cannot catch a fish the model missed completely.

Resampling whole cameras 1,000 times gives 19.7% to 36.9% on seen cameras and 18.5% to 22.7% on unseen cameras. The dotted line is the best any ordering could do. The figures are in [results/trust/calibration_routing_int8.json](results/trust/calibration_routing_int8.json). To redraw the chart from the saved detections in `results/trust/`, run `python -m haulsight.trust.calibration --model int8` (it reads camera IDs from the Fishnet label CSV, see Run it); `python -m haulsight.trust.predict --model int8` re-creates the detections.

**Adapting to new cameras**

The trained model was fine-tuned on a few labelled frames from cameras it had never seen, then tested on 1,714 other frames from those cameras.

| Labelled frames | New cameras mAP50 (mean) | Range over 3 draws | Change | New cameras, fish classes only | Seen cameras mAP50 |
|---:|---:|:---:|---:|---:|---:|
| 0 | 0.278 | one model | none | 0.208 | 0.518 |
| 50 | 0.364 | 0.344 to 0.385 | +0.086 | 0.290 | 0.502 |
| 100 | 0.411 | 0.394 to 0.424 | +0.133 | 0.337 | 0.482 |
| 200 | 0.459 | 0.445 to 0.477 | +0.181 | 0.386 | 0.458 |

![Recovery on new cameras](results/adaptation.png)

About 200 labelled frames, spread over 23 new cameras, raise mAP50 on new cameras from 0.278 to 0.459 (the test frames cover those 23 and 3 more that had no frames to give). Even 50 frames, about two per camera, give 0.364. The cost is forgetting: accuracy on the original cameras falls from 0.518 to 0.458. Adding 400 old training images to the fine-tuning did not give a better balance than a lower learning rate in the tuning runs.

Whole sequences go either to fine-tuning or to testing, near-duplicate test frames are dropped, and the fine-tuning setting was chosen on a separate group of cameras. The starting score is lower than the 0.348 above because these are different test frames, with more per sequence and no opah. Fine-tuning and test frames come from the same cameras, and may come from the same trips, so this does not show accuracy on later trips.

**Choosing which frames to label.** Choosing frames by low model confidence did **not** beat random choice when labels were scarce. With 50 frames it scored 0.314 mAP50 against 0.364 for random, and lost in all three runs. With 100 frames the two were close (0.400 against 0.411), and with 200 frames uncertainty sampling was slightly ahead (0.473 against 0.459, ahead in two of three runs), a gap within the run-to-run spread. Low-confidence frames came from fewer cameras, but keeping the same number of frames per camera as the random draw did not help either. A likely reason is that the least confident frames are the hardest and least typical ones, which teach little when there are very few of them.

![Choosing which frames to label](results/active_learning.png)

Both methods chose from the same shuffled list of candidates in each run, and used the same fine-tuning setting, seeds and 1,714 test frames. The selection rule was fixed before any score was seen. Repeating one random run gave exactly the same score. Full tables: [RESULTS.md](RESULTS.md#8-choosing-frames-by-uncertainty).

**FP32 against INT8** (1,500 validation images, 640 px, all on CPU)

| Model         |   Size (MB) |   mAP50 |   mAP50-95 |   Whole call (ms) | Whole call, fastest to slowest pass   |   Model only (ms) | Model only, fastest to slowest pass   |
|:--------------|------------:|--------:|-----------:|------------------:|:--------------------------------------|------------------:|:--------------------------------------|
| PyTorch FP32  |         5.4 |   0.441 |      0.282 |              46.6 | 40.8 to 49.6                          |              37.9 | 31.9 to 39.9                          |
| ONNX FP32     |         9.9 |   0.441 |      0.282 |              31.8 | 27.6 to 33.7                          |              20.8 | 17.6 to 21.4                          |
| OpenVINO FP32 |        10   |   0.441 |      0.282 |              30.8 | 26.8 to 31.9                          |              21.8 | 18.8 to 23.7                          |
| OpenVINO INT8 |         3.3 |   0.432 |      0.276 |              17.9 | 16.6 to 19.0                          |               9.6 | 8.7 to 11.3                           |

![Speed against accuracy](results/speed_vs_accuracy.png)

INT8 makes the model about 3 times smaller than the FP32 exports for a loss of 0.009 mAP50. The whole call is 1.7 times faster with INT8 (30.8 to 17.9 ms) and the model alone is 2.3 times faster (21.8 to 9.6 ms), because reading and resizing the image takes the same time either way. These runs use OpenVINO's default number of threads. The next table limits the threads, so its times are longer, but the speed-up is about the same. Times are the median of five alternating passes over 100 images. The PyTorch file stores half-precision weights, so its size is not comparable with the FP32 exports.

**With less compute: earlier validation run** (OpenVINO, the model's own time without loading or resizing the image, validation images)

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

On the test images INT8 loses up to 0.013 mAP50 against the FP32 export: 0.521 to 0.508 on cameras seen in training, 0.340 to 0.340 (a loss of less than 0.0001) on new cameras. The first table in this section is the earlier run on the validation images; its 640 px figures (75.6 to 31.1 ms, 2.4 times faster, 0.006 less mAP50) did not reproduce exactly. In that earlier run, INT8 at 480 px was 4.4 times faster than FP32 at 640 px for 0.013 less. This is still a laptop CPU, so the table shows how speed scales, not the speed of a vessel device. These INT8 models were calibrated separately from the one above, so their accuracy differs slightly. Peak memory is the whole process, including Python.

**Emulated edge limits** (the INT8 model in a Docker container)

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

**Event pipeline** on one clip: 68 ordered frames (Fishnet sequence 4691) from the official test split, from a camera that is not in the training split.

| | |
|---|---|
| Fish counted | 3 (1 Bigeye tuna, 2 Albacore) |
| Flagged for review | 1 (the Bigeye tuna) |
| Frames processed | 51 of 68 |
| Event record | 0.58 KB, against 3.83 MB for the clip |

The pipeline followed three fish. Fishnet labels two of them as albacore: the flagged one, which the pipeline called bigeye most often, and one of the two it called albacore. The third has no Fishnet label, and other fish can be partly seen, so this doesn't show that the count is right. This is a single clip, and an early version that counted one fish twice was fixed after looking at it, so it illustrates the idea and does not measure counting accuracy. The share of frames skipped follows directly from the simulated haul window.

The same event drawn from the predicted boxes alone, without any camera picture:

![Replay of the catch event](results/event/replay.gif)
![Chart of the three tracked fish over the simulated 2 to 12 s haul window, one coloured strip per frame for the species the model named. Fish 1 is named Bigeye tuna, Yellowfin tuna and Albacore in turn, with average confidence 0.40, and is sent to a person. Fish 2 and Fish 3 are named Albacore every time, with average confidence 0.58 and 0.75, and are accepted.](results/event/timeline.png)

**Crew blur.** On single test images, the 0.25 confidence threshold used here properly covers 73.1% of labelled people and hides 23.8% of fish. At 0.05 it covers 82.7% but hides 30.3%. This is not reliable enough to use without a check.

## Run it
```bash
python -m venv .venv                 # then activate it
# Windows with an NVIDIA GPU: install PyTorch with CUDA first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 1. Labels: download foid_labels_v100.zip (10 MB) from https://www.fishnet.ai/download and unzip it
CSV=data/fishnet_labels/foid_labels_v100.csv

# 2. Choose a subset, download only those images (about 2 GB of the 36 GB archive), convert the labels
python fishnet_to_yolo.py --csv $CSV --select-ids data/subset_ids.txt
python fetch_fishnet.py --ids data/subset_ids.txt --out data/fishnet_images
python fishnet_to_yolo.py --csv $CSV --images data/fishnet_images

# 3. Train, test and benchmark
python train.py --data data/fishnet/data.yaml --epochs 30 --workers 1
BEST=runs/detect/runs/fish/weights/best.pt
python evaluate.py --weights $BEST --data data/fishnet/data.yaml --csv $CSV
python benchmark.py --weights $BEST --data data/fishnet/data.yaml
python edge_benchmark.py --weights $BEST --data data/fishnet/data.yaml
python emulated_edge.py               # needs Docker

# 4. Adapt to new cameras: downloads about 0.8 GB more, then about 25 minutes on a laptop GPU
python adapt_cameras.py prepare --csv $CSV
python adapt_cameras.py tune
python adapt_cameras.py run
python adapt_cameras.py report
python active_learning.py select --csv $CSV   # frames chosen by uncertainty
python active_learning.py run
python active_learning.py report
python error_breakdown.py

# 5. Event pipeline on a held-out clip
INT8=runs/detect/runs/fish/weights/best_int8_openvino_model
python make_clip.py --csv $CSV
python event_pipeline.py --weights $INT8 --video data/clip_seq4691.mp4 --simulate-haul 2 12
python make_showcase.py                # the blurred example pictures and clip
python make_replay.py                  # replay and timeline without camera pictures
python blur_tradeoff.py --weights $INT8
```
`HaulSight.ipynb` walks through all of it with the outputs saved. It shows only Fishnet pictures that were blurred and then checked by eye.

## Known limitations
- **Public stills, simulated sensor.** The clip is a run of Fishnet stills joined at a nominal 5 frames per second, because the real time between frames is not published. No real sensor data was used.
- **Laptop CPU only.** Real speed, memory and power figures need the target device. A model of this size is unlikely to suit a basic microcontroller.
- **Cameras, not vessels.** Fishnet gives camera ids but no vessel ids. A new camera is the closest stand-in for a new vessel, and some of these cameras may share one.
- **One training run.** The detector was trained once, with one seed.
- **Weak on new cameras and rare species.** Bigeye tuna and mahi mahi score poorly. Opah and mahi mahi have few test boxes, so their scores are not reliable.
- **Missing labels.** Some Fishnet images leave visible crew unlabelled. In about 21% of the validation images (316 of 1,500), a COCO-trained detector found a person although the image has no Human label. That is an estimate, and it means the Human score is affected.
- **The crew blur misses people**, even though each blur is held for 8 frames.
- **Counting is not validated.** There is no ground-truth count, and a fish that is hidden and reappears could be counted twice.
- **Review flags use fixed thresholds**, not calibrated uncertainty.

## Next steps
- Fuse real sensor streams (position, depth, temperature, gear signals) to segment fishing events automatically instead of using a simulated haul window.
- Run it on real vessel hardware and measure speed, temperature and power.
- Improve species naming on unseen cameras, with images from more vessels, and test adaptation one vessel at a time.
- Use a dedicated person detector for the crew blur.
- Calibrate confidence so review flags reflect true error rates, and evaluate separately for difficult conditions (night, spray, crowded decks).

## Data, licence and credits
**Fishnet Open Images Database v1.0.0**, published by **The Nature Conservancy** (2022), https://www.fishnet.ai. Its [download page](https://www.fishnet.ai/download) licenses it under [Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/). Anyone may use and adapt it with credit, a link to the licence and a note of any changes, and adapted material must be shared under the same licence.

- **Dataset images in `results/`.** The Fishnet pictures are in `results/showcase/`, with copies in the notebook and the report, and changed versions on the website (`docs/img/` and `website/src/media/`). They come from the Fishnet Open Images Database (The Nature Conservancy) and are shared under CC BY-SA 4.0, with people blurred, not under the code licence. The other files in `results/` are charts or box-only graphics generated by this project. Changes to the Fishnet pictures: scaled, joined into a clip, people blurred, predicted boxes and captions added. Everything else is downloaded from the original source into `data/`, which git ignores.
- **How people were blurred.** Areas came from Fishnet's labels, two detectors and regions marked by hand, with a wide margin, and stay blurred for 1 second before and after in the clip. Each published frame was then checked by eye. The pipeline's own automatic blur is less reliable than this (see Results).
- Changes made here: a subset was chosen, boxes were clipped and converted to YOLO format, and rare species were grouped.
- Some Fishnet images carry a printed "All Rights Reserved" notice despite the dataset licence. Check any image before you publish it.

Paper: J. Kay and M. Merrifield, *The Fishnet Open Images Database: A Dataset for Fish Detection and Fine-Grained Categorization in Fisheries*, CVPR Workshops (FGVC8), 2021.

## Code licence
The code is licensed under **AGPL-3.0** ([GNU Affero General Public License v3.0](LICENSE)), in line with the Ultralytics library that it builds on. The pictures in `results/showcase/` and the dataset itself are under CC BY-SA 4.0, described above.

Third-party photos, video and fonts used on the site keep their own licences and are not covered by the code licence. [CREDITS.md](CREDITS.md) lists each one with its author, link, licence and changes.

## Tools
Python, PyTorch, Ultralytics YOLO26, ByteTrack, ONNX, ONNX Runtime, OpenVINO, NNCF (INT8), OpenCV, pandas, Matplotlib.
