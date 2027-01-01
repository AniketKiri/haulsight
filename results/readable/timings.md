# Timings

The model takes 62.7 ms to check one picture before compressing and 28.3 ms after, on a laptop with one processor thread.

![Timings](timings.svg)

| Where | Model | Model only | Whole step | Slowest 5% | Peak memory |
|:---|---:|---:|---:|---:|---:|
| Laptop, 1 thread | Original | 62.7 ms (60.6 to 66.8 ms) | 71.6 ms (69.1 to 75.1 ms) | 75.3 ms | 173 MB |
| Laptop, 1 thread | Compressed | 28.3 ms (27.8 to 29.5 ms) | 36.8 ms (36.1 to 39.1 ms) | 39.5 ms | 165 MB |
| Docker, 1 CPU and 1 GB | Original | 61.3 ms (60.0 to 62.9 ms) | 67.4 ms (66.0 to 69.4 ms) | 71.3 ms (69.2 to 99.5 ms) | 215 MB |
| Docker, 1 CPU and 1 GB | Compressed | 28.1 ms (27.8 to 29.0 ms) | 34.0 ms (33.5 to 35.5 ms) | 36.6 ms | 207 MB |

The middle of 10 runs of 100 pictures each, with the lowest and highest run in brackets. Processor: 12th Gen Intel(R) Core(TM) i9-12900H. All tests ran on a laptop, not on a small device or a vessel.

---

**On the website:** [read it with the other results](https://aniketkiri.github.io/haulsight/results.html#timing)  
**Raw file:** [final_timing.json](../trust/final_timing.json)  
**Made by:** [haulsight/trust/final_timing.py](../../haulsight/trust/final_timing.py)  
[All eight results](README.md)
