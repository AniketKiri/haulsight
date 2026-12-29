**Correction, 29 December 2026:** the 42.2% below (cameras seen in training, found with the right species) was replaced by **48.0%**, mainly because the script behind this table counted 136 repeated labels as missed fish and left out 89 fish labelled "Unknown". The model and its predictions did not change. Source: [results/trust/fish_outcomes_int8.json](https://github.com/AniketKiri/haulsight/blob/main/results/trust/fish_outcomes_int8.json).

| Cameras          |   Images |   Labelled fish | Found   | Right species, of those found   | Found with the right species   | Predictions with no matching label   |
|:-----------------|---------:|----------------:|:--------|:--------------------------------|:-------------------------------|:-------------------------------------|
| seen in training |      872 |            1371 | 53.4%   | 79.1%                           | 42.2%                          | 26.0%                                |
| never seen       |      628 |             851 | 56.2%   | 62.1%                           | 34.9%                          | 29.0%                                |
