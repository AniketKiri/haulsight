# Is it honest about being unsure?

After one correction, the average gap between how sure it says it is and how often it is right is 9.1% on known cameras and 3.9% on new ones.

![Is it honest about being unsure?](confidence.svg)

Teal is cameras the model knows, or the compressed model. Coral is new cameras.

| Average gap between how sure it says it is and how often it is right | Known cameras | New cameras |
|:---|---:|---:|
| Before the correction | 13.6% | 6.6% |
| After the correction | 9.1% | 3.9% |

**What checking the least sure results first would catch** (wrong names and false alarms)

| Share checked | Known cameras | New cameras | At random |
|:---|---:|---:|---:|
| 5% | 14.9% | 10.5% | 5% |
| 10% | 28.5% | 21.3% | 10% |
| 20% | 51.2% | 39.2% | 20% |

A fish that the model missed completely can't be caught this way.

**Known cameras, step by step, after the correction**

| How sure it said it was | How often it was right | Detections |
|:---|---:|---:|
| 7% to 13% | 50.0% | 8 |
| 13% to 20% | 38.0% | 192 |
| 20% to 27% | 45.0% | 160 |
| 27% to 33% | 58.1% | 105 |
| 33% to 40% | 56.7% | 104 |
| 40% to 47% | 50.0% | 94 |
| 47% to 53% | 59.4% | 101 |
| 53% to 60% | 73.1% | 104 |
| 60% to 67% | 74.8% | 119 |
| 67% to 73% | 73.2% | 127 |
| 73% to 80% | 85.0% | 153 |
| 80% to 87% | 88.7% | 257 |
| 87% to 93% | 93.9% | 411 |
| 93% to 100% | 99.3% | 715 |

**New cameras, step by step, after the correction**

| How sure it said it was | How often it was right | Detections |
|:---|---:|---:|
| 7% to 13% | 33.3% | 6 |
| 13% to 20% | 20.2% | 248 |
| 20% to 27% | 30.5% | 190 |
| 27% to 33% | 42.1% | 164 |
| 33% to 40% | 41.1% | 146 |
| 40% to 47% | 50.9% | 114 |
| 47% to 53% | 56.5% | 124 |
| 53% to 60% | 56.6% | 136 |
| 60% to 67% | 66.3% | 166 |
| 67% to 73% | 73.1% | 134 |
| 73% to 80% | 78.1% | 196 |
| 80% to 87% | 83.3% | 198 |
| 87% to 93% | 87.6% | 282 |
| 93% to 100% | 92.7% | 288 |

---

**On the website:** [read it with the other results](https://aniketkiri.github.io/haulsight/results.html#sure)  
**Raw file:** [calibration_routing_int8.json](../trust/calibration_routing_int8.json)  
**Made by:** [haulsight/trust/calibration.py](../../haulsight/trust/calibration.py)  
[All eight results](README.md)
