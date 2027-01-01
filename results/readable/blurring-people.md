# Blurring people

The automatic blur missed 17.8% of labelled people on known cameras and 19.9% on new ones, so a person must check it.

![Blurring people](blurring-people.svg)

Teal is cameras the model knows, or the compressed model. Coral is new cameras.

| Labelled people | Known cameras | New cameras |
|:---|---:|---:|
| How many were tested | 1,968 | 2,052 |
| Not blurred at all | 17.8% (4.1% to 38.5%) | 19.9% (9.0% to 50.7%) |
| Less than half blurred | 20.6% (6.3% to 42.5%) | 26.2% (15.5% to 54.0%) |
| Less than 90% blurred | 26.6% (12.6% to 48.2%) | 34.2% (25.1% to 59.0%) |

This is the automatic blur alone, in single pictures. The range in brackets is what each result could plausibly be. Don't use the automatic blur without a person checking it.

---

**On the website:** [read it with the other results](https://aniketkiri.github.io/haulsight/results.html#privacy)  
**Raw file:** [privacy.json](../trust/privacy.json)  
**Made by:** [haulsight/trust/privacy.py](../../haulsight/trust/privacy.py)  
[All eight results](README.md)
