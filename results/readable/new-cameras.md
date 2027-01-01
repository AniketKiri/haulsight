# Learning new cameras

200 labelled pictures raised its score on new cameras from 0.278 to 0.459. On cameras it already knew, the score fell from 0.518 to 0.458.

![Learning new cameras](new-cameras.svg)

Teal is cameras the model knows, or the compressed model. Coral is new cameras.

| Score (mAP50, 0 to 1) | New cameras | Cameras it already knew |
|:---|---:|---:|
| Before | 0.278 | 0.518 |
| After 200 labelled pictures, run 1 | 0.477 | 0.456 |
| After 200 labelled pictures, run 2 | 0.445 | 0.462 |
| After 200 labelled pictures, run 3 | 0.456 | 0.457 |
| **Average of the three runs** | **0.459** | **0.458** |

Scored on 1,714 pictures from new cameras and 872 from cameras it knew. The full experiment, with 50 and 100 pictures too, is in [adaptation.md](../adaptation.md).

---

**On the website:** [read it with the other results](https://aniketkiri.github.io/haulsight/results.html#adapting)  
**Raw file:** [adaptation_check.json](../trust/adaptation_check.json)  
**Made by:** [haulsight/trust/adaptation_check.py](../../haulsight/trust/adaptation_check.py)  
[All eight results](README.md)
