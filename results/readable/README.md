# Results you can read

The results that the website and the dashboard quote, with their tables. `python website/build.py` writes these pages from the raw files.

| Result | In short | Raw file |
|:---|:---|:---|
| [Found, misnamed and missed fish](fish-outcomes.md) | Of every 100 labelled fish on cameras it knows, 48 got the right name, 12 got the wrong name and 40 were missed. On new cameras it was 34, 23 and 43. | [fish_outcomes_int8.json](../trust/fish_outcomes_int8.json) |
| [Kinds of mistake](mistakes.md) | Missed fish is the most common mistake: 40.4 in every 100 labelled fish on known cameras and 43.0 on new ones. | [error_buckets.json](../trust/error_buckets.json) |
| [Is it honest about being unsure?](confidence.md) | After one correction, the average gap between how sure it says it is and how often it is right is 9.1% on known cameras and 3.9% on new ones. | [calibration_routing_int8.json](../trust/calibration_routing_int8.json) |
| [Scores for each fish](species.md) | On cameras it knows, opah (few examples) scores highest at 0.752 out of 1, and mahi mahi (few examples) lowest at 0.122. The lines show the range each score could fall in. | [species.csv](../trust/species.csv) |
| [Timings](timings.md) | The model takes 62.7 ms to check one picture before compressing and 28.3 ms after, on a laptop with one processor thread. | [final_timing.json](../trust/final_timing.json) |
| [Learning new cameras](new-cameras.md) | 200 labelled pictures raised its score on new cameras from 0.278 to 0.459. On cameras it already knew, the score fell from 0.518 to 0.458. | [adaptation_check.json](../trust/adaptation_check.json) |
| [Blurring people](blurring-people.md) | The automatic blur missed 17.8% of labelled people on known cameras and 19.9% on new ones, so a person must check it. | [privacy.json](../trust/privacy.json) |
| [The clip with Fish 1](clip-and-record.md) | The clip is 3.83 MB. The record HaulSight wrote about it is 0.58 KB. The squares are drawn to scale. | [summary.json](../event/summary.json) |
| [Overall scores of the model](model-scores.md) | The original model scores 0.518 out of 1 on cameras it knows and 0.348 on new ones. Compressed, it scores 0.508 and 0.340. | [baseline_accuracy_clean.json](../trust/baseline_accuracy_clean.json) |
| [The easy clip in the demo](demo-clip.md) | One albacore in clear view. The model counted it once and had nothing for a person to check. | [summary.json](../event_showcase/summary.json) |
