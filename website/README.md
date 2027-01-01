# Website source

`docs/` is what GitHub Pages serves. Everything in it is built from here and from the results files, so edit these files and rebuild.

| Page | Wording and layout | Built by |
|---|---|---|
| `docs/index.html` | `website/src/index.html`, `site.css`, `site.js`, `opening.js` | `python website/build.py` |
| `results/readable/` | `website/readable.py` | `python website/build.py` |
| `docs/results.html` | `haulsight/dashboard.py` | `python -m haulsight.dashboard` |
| `docs/trust_report.html` | `haulsight/trust/report.py` | `python -m haulsight.trust.report` |
| `docs/trust_report.pdf` | `website/src/trust_report.tex` | `python website/report_pdf.py` (needs pdflatex) |

`python website/build.py --all` builds all four. To view the site, run `python -m http.server --directory docs`.

**Numbers.** None is typed in. `[[acc>size_mb>int8_openvino|f1]]` means: read that key from the accuracy file and show one decimal place. The short names are at the top of `build.py`.

**Checks.** `python -m unittest tests.test_site` reads every number on the pages and in the report again from its results file, and checks every link. `python -m haulsight.dashboard_check` prints the dashboard's check line by line (it needs the saved detections, which are not in the repository).

**Opening.** `src/opening.js` moves the opening from the scroll position. Its pictures and footage are in `src/media/open/`, made by `opening_media.py` from originals that are kept outside this repository. `CREDITS.md` lists every source, its licence and what was changed.

**Line drawings.** `docs/figure.js` is made from `src/figure/`: the Hairline engine (`kernel.js`, MIT, unchanged), its Riffle figure with our results files (`files.js`), our own drawing (`deck.js`) and `mount.js`.

**Records.** "How it works" shows `results/event_showcase/`, which is `event_pipeline.py` run on the frames in the picture: frames 3 to 23, joined at 5 a second with `--simulate-haul 0 4`. The Fish 1 table shows `results/event/`, a harder clip whose footage is not published.

**Example pictures.** `example_pictures.py` remakes the ten public example frames in `src/media/photos/` with the blur of `make_showcase.py` and writes what the model said to `results/showcase/examples.json`. The build draws the boxes and words from that file. Run it from a folder that has `data/` and `runs/`, then look at every picture.

**Footage.** The clip in the opening, on the dashboard and in `src/media/deck.jpg` are frames 3 to 23 of the approved clip from `results/showcase/clip.gif`, at 1280 pixels: Fishnet images, CC BY-SA 4.0, people blurred. The clip loops forwards and then backwards. The page draws the boxes, names and confidence that `event_pipeline.py` wrote for these frames (`results/event_showcase/boxes.csv`, copied into `opening.json`). It named the fish yellowfin in the first three pictures and albacore in the rest. An earlier version drew boxes from a separate run of the model on the original JPG files. Those differed a little because the pipeline reads the frames from a compressed video. Do not add other footage without checking every frame.

**Fonts.** Hanken Grotesk is under the SIL Open Font License (`src/fonts/OFL-hanken-grotesk.txt`); `src/plotfont/` holds two fixed weights of it for the charts. Latin Modern is under the GUST Font License (`src/fonts/GFL-latin-modern.txt`).
