# Kinds of mistake

Missed fish is the most common mistake: 40.4 in every 100 labelled fish on known cameras and 43.0 on new ones.

![Kinds of mistake](mistakes.svg)

Teal is cameras the model knows, or the compressed model. Coral is new cameras.

| Mistakes per 100 labelled fish | Known cameras | New cameras | Confirmed difference |
|:---|---:|---:|---:|
| Missed fish | 40.4 (24.9 to 54.3) | 43.0 (36.3 to 56.5) | no |
| Wrong name | 11.6 (7.2 to 18.9) | 21.8 (18.3 to 30.8) | yes |
| Second box on one fish | 4.1 (2.2 to 7.4) | 8.8 (4.4 to 10.5) | no |
| Right name, box misplaced | 4.2 (1.3 to 7.2) | 2.1 (1.0 to 3.2) | no |
| Wrong name, box misplaced | 2.0 (1.4 to 3.0) | 5.5 (4.2 to 8.8) | yes |
| Box with no fish | 5.1 (2.8 to 8.7) | 6.7 (3.6 to 14.1) | no |

The range in brackets is what each result could plausibly be, from resampling whole cameras. "Confirmed" means the range of the difference leaves out zero.

---

**On the website:** [read it with the other results](https://aniketkiri.github.io/haulsight/results.html#fails)  
**Raw file:** [error_buckets.json](../trust/error_buckets.json)  
**Made by:** [haulsight/trust/errors.py](../../haulsight/trust/errors.py)  
[All eight results](README.md)
