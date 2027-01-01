# Scores for each fish

On cameras it knows, opah (few examples) scores highest at 0.752 out of 1, and mahi mahi (few examples) lowest at 0.122. The lines show the range each score could fall in.

![Scores for each fish](species.svg)

Teal is cameras the model knows, or the compressed model. Coral is new cameras.

| Fish | Known cameras | Examples | New cameras | Examples |
|:---|---:|---:|---:|---:|
| Albacore | 0.685 (0.382 to 0.825) | 493 | 0.415 (0.199 to 0.529) | 324 |
| Yellowfin tuna | 0.535 (0.451 to 0.601) | 476 | 0.388 (0.240 to 0.469) | 349 |
| Bigeye tuna | 0.336 (0.025 to 0.572) | 42 | 0.071 (0.034 to 0.181) | 71 |
| Mahi mahi | 0.122 (0.003 to 0.374) | 28 | 0.065 (0.015 to 0.233) | 27 |
| Opah | 0.752 (0.354 to 0.995) | 25 | not scored | 2 |
| Other fish | 0.308 (0.062 to 0.626) | 260 | 0.310 (0.053 to 0.475) | 81 |
| **All classes, people included** | 0.509 (0.341 to 0.615) |  | 0.340 (0.222 to 0.395) |  |

The score is mAP50, from 0 to 1, where 1 is perfect. The range in brackets is what each score could plausibly be. Scores that rest on few examples are uncertain.

The pictures come from 35 known and 27 new cameras. The overall score here comes from this project's own scorer, so it differs slightly from [the model scores](model-scores.md).

---

**On the website:** [read it with the other results](https://aniketkiri.github.io/haulsight/results.html#species)  
**Raw file:** [species.csv](../trust/species.csv)  
**Made by:** [haulsight/trust/species.py](../../haulsight/trust/species.py)  
[All the results](README.md)
