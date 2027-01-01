# Overall scores of the model

The original model scores 0.518 out of 1 on cameras it knows and 0.348 on new ones. Compressed, it scores 0.508 and 0.340.

![Overall scores of the model](model-scores.svg)

Teal is cameras the model knows, or the compressed model. Coral is new cameras.

| Overall score (mAP50, 0 to 1) | Known cameras | New cameras |
|:---|---:|---:|
| Original (FP32, PyTorch) | 0.518 | 0.348 |
| Original, converted (FP32, OpenVINO) | 0.521 | 0.340 |
| Compressed (INT8, OpenVINO) | 0.508 | 0.340 |

**The stricter score** (mAP50-95, which also asks for tighter boxes)

| Model | Known cameras | New cameras |
|:---|---:|---:|
| Original (FP32, PyTorch) | 0.328 | 0.218 |
| Original, converted (FP32, OpenVINO) | 0.329 | 0.210 |
| Compressed (INT8, OpenVINO) | 0.320 | 0.201 |

| File size |  |
|:---|---:|
| Original | 10.0 MB |
| Compressed | 3.3 MB |

| Tested on | Known cameras | New cameras |
|:---|---:|---:|
| Pictures | 872 | 628 |
| Cameras | 35 | 27 |

---

**On the website:** [read it with the other results](https://aniketkiri.github.io/haulsight/results.html#scores)  
**Raw file:** [baseline_accuracy_clean.json](../trust/baseline_accuracy_clean.json)  
**Made by:** [haulsight/trust/baseline.py](../../haulsight/trust/baseline.py)  
[All the results](README.md)
