# Found, misnamed and missed fish

Of every 100 labelled fish on cameras it knows, 48 got the right name, 12 got the wrong name and 40 were missed. On new cameras it was 34, 23 and 43.

![Found, misnamed and missed fish](fish-outcomes.svg)

Teal is cameras the model knows, or the compressed model. Coral is new cameras.

| Out of every 100 labelled fish | Known cameras | New cameras |
|:---|---:|---:|
| Found, with the right name | 48.0 | 34.3 |
| Found, but given the wrong name | 11.6 | 22.7 |
| Missed | 40.4 | 43.0 |

| Counted | Known cameras | New cameras |
|:---|---:|---:|
| Pictures | 872 | 628 |
| Labelled fish | 1,324 | 854 |
| Right name | 635 | 293 |
| Wrong name | 154 | 194 |
| Missed | 535 | 367 |

Each labelled fish is counted once. A fish counts as found when the model's box overlaps its label by at least half.

---

**On the website:** [read it with the other results](https://aniketkiri.github.io/haulsight/#accuracy)  
**Raw file:** [fish_outcomes_int8.json](../trust/fish_outcomes_int8.json)  
**Made by:** [haulsight/trust/outcomes.py](../../haulsight/trust/outcomes.py)  
[All eight results](README.md)
