# Choosing frames by uncertainty

No fine-tuning: 0.278 on new cameras, 0.518 on seen cameras. Same test frames, setting and seeds as the random runs.

| Labelled frames   | Chosen by           | New cameras mAP50   | Range over 3 runs   | Against random   | Each run against random   | Fish classes only   | Seen cameras mAP50   |
|:------------------|:--------------------|:--------------------|:--------------------|:-----------------|:--------------------------|:--------------------|:---------------------|
| 50                | random              | 0.364               | 0.344 to 0.385      |                  |                           | 0.290               | 0.502                |
| 50                | uncertain           | 0.314               | 0.293 to 0.325      | -0.050           | -0.039, -0.018, -0.092    | 0.247               | 0.459                |
| 50                | uncertain, balanced | 0.340               | 0.334 to 0.347      | -0.024           | -0.016, -0.010, -0.045    | 0.265               | 0.475                |
| 100               | random              | 0.411               | 0.394 to 0.424      |                  |                           | 0.337               | 0.482                |
| 100               | uncertain           | 0.400               | 0.391 to 0.409      | -0.012           | -0.033, +0.015, -0.017    | 0.326               | 0.458                |
| 100               | uncertain, balanced | 0.390               | 0.388 to 0.393      | -0.021           | -0.035, -0.006, -0.023    | 0.312               | 0.455                |
| 200               | random              | 0.459               | 0.445 to 0.477      |                  |                           | 0.386               | 0.458                |
| 200               | uncertain           | 0.473               | 0.466 to 0.480      | +0.013           | -0.010, +0.027, +0.024    | 0.402               | 0.448                |
| 200               | uncertain, balanced | 0.452               | 0.446 to 0.463      | -0.007           | -0.031, +0.003, +0.007    | 0.378               | 0.451                |

AP50 per class on the new cameras (mean of 3 runs):

| Labelled frames   | Chosen by           | Human   | Albacore   | Yellowfin tuna   | Bigeye tuna   | Mahi mahi   | OTHER   |
|:------------------|:--------------------|:--------|:-----------|:-----------------|:--------------|:------------|:--------|
| 50                | random              | 0.735   | 0.544      | 0.554            | 0.084         | 0.189       | 0.077   |
| 50                | uncertain           | 0.648   | 0.525      | 0.434            | 0.128         | 0.113       | 0.038   |
| 50                | uncertain, balanced | 0.716   | 0.480      | 0.520            | 0.063         | 0.172       | 0.092   |
| 100               | random              | 0.780   | 0.572      | 0.602            | 0.153         | 0.263       | 0.097   |
| 100               | uncertain           | 0.768   | 0.605      | 0.597            | 0.188         | 0.162       | 0.078   |
| 100               | uncertain, balanced | 0.780   | 0.577      | 0.596            | 0.123         | 0.191       | 0.072   |
| 200               | random              | 0.825   | 0.642      | 0.658            | 0.195         | 0.328       | 0.106   |
| 200               | uncertain           | 0.826   | 0.694      | 0.669            | 0.239         | 0.276       | 0.131   |
| 200               | uncertain, balanced | 0.822   | 0.641      | 0.655            | 0.220         | 0.261       | 0.115   |

What each method chose (mean of 3 runs):

| Frames   | Chosen by           | Mean confidence   | Cameras   | Share from the largest camera   | Labelled fish per frame   | Frames without a labelled fish   | Shared with the random draw   |
|:---------|:--------------------|:------------------|:----------|:--------------------------------|:--------------------------|:---------------------------------|:------------------------------|
| 50       | random              | 0.387             | 23.0      | 6%                              | 1.04                      | 15%                              | 100%                          |
| 50       | uncertain           | 0.122             | 17.0      | 23%                             | 1.14                      | 12%                              | 17%                           |
| 50       | uncertain, balanced | 0.175             | 23.0      | 6%                              | 0.99                      | 12%                              | 25%                           |
| 100      | random              | 0.378             | 23.0      | 5%                              | 1.04                      | 14%                              | 100%                          |
| 100      | uncertain           | 0.167             | 19.7      | 14%                             | 1.11                      | 12%                              | 26%                           |
| 100      | uncertain, balanced | 0.217             | 23.0      | 5%                              | 0.96                      | 17%                              | 39%                           |
| 200      | random              | 0.382             | 23.0      | 6%                              | 1.07                      | 10%                              | 100%                          |
| 200      | uncertain           | 0.223             | 22.0      | 18%                             | 1.14                      | 9%                               | 41%                           |
| 200      | uncertain, balanced | 0.274             | 23.0      | 6%                              | 1.03                      | 12%                              | 57%                           |

Repeat of one random run (200 frames, run 0): 0.4765, against 0.4765 the first time.
