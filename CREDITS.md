# Credits for third-party photos, video and fonts

The HaulSight site and reports use photos, video and fonts made by other people. **Each item below keeps its own licence. None of it, including the Fishnet footage and pictures, is covered by this repository's code licence (AGPL-3.0).**

The vessel and bridge shown are stock images. HaulSight has not been fitted to a vessel.

The two videos and two photos were downloaded on 29 December 2026. The originals are not kept in this repository.

## Video from Pexels
Used under the [Pexels licence](https://www.pexels.com/license/). Only edited, cropped, graded and compressed frames belong in this repository, never the original videos.

| Used for | Source | Author | Changes |
|---|---|---|---|
| Fishing vessel | [Drone footage of a fishing vessel on the sea at sunset](https://www.pexels.com/video/drone-footage-of-a-fishing-vessel-on-the-sea-at-sunset-15774455/) | Domènico Riccèlli | 91 frames taken from it, cropped, resized (enlarged on wide screens), neighbouring frames blended while scrolling, colour graded from sunset to dusk, darkened behind text, hull number blurred in every frame, compressed |
| Camera lens | [A close-up shot of a camera iris](https://www.pexels.com/video/a-close-up-shot-of-a-camera-iris-5245970/) | Hemanth K M | 49 frames taken from it, cropped, resized (enlarged on wide screens), neighbouring frames blended while scrolling, colour graded, darkened behind text, a reflection blurred, HaulSight footage placed in the opening, compressed |

## Photos of the trawler Le Précurseur
Credit: **Olivier Dugornay, Ifremer, CC BY 4.0**. Licence: [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).

| Used for | Source | Changes |
|---|---|---|
| Side of the bridge | [Ifremer 00776, 88784](https://commons.wikimedia.org/wiki/File:Passerelle_du_chalutier_Le_Pr%C3%A9curseur_(Ifremer_00776-88784).jpg) | Bridge cut out from the sky and sea so that it passes in front of the vessel video, cropped, resized, colour graded, its edges darkened, compressed |
| Bridge | [Ifremer 00760-87154, 45847](https://commons.wikimedia.org/wiki/File:Passerelle_du_chalutier_Le_Pr%C3%A9curseur_(Ifremer_00760-87154_-_45847).jpg) | Cropped to leave out a person and the ship's name, resized, colour graded, darkened and softened, noise reduced, maker's names blurred, the glass of one monitor cut out and HaulSight footage placed behind its frame, with a shadow, a reflection and a faint glow added, enlarged on wide screens, compressed |

Ifremer and the authors have not endorsed HaulSight.

## Fonts
| Font | Used for | Authors | Licence | Changes |
|---|---|---|---|---|
| Hanken Grotesk | Main site, dashboard and charts | The Hanken Grotesk Project Authors | [SIL Open Font License 1.1](website/src/fonts/OFL-hanken-grotesk.txt) | Converted to WOFF2. The two chart fonts in `website/src/plotfont/` are single weights made from it, renamed "Hanken Site", under the same licence |
| Latin Modern | Web version of the report | B. Jackowski and J. M. Nowacki, for the GUST e-foundry | [GUST Font License](website/src/fonts/GFL-latin-modern.txt) | Converted to WOFF2 |

The two line drawings run on the engine of [Hairline](https://github.com/lucasmarkes/hairline) by Lucas Marques, under the [MIT licence](website/src/figure/LICENSE), unchanged in `website/src/figure/kernel.js`. The drawer of cards is its Riffle figure, changed so that each card opens a results file. The camera and deck are our own drawing.

The PDF reports also contain the fonts that LaTeX places in them. The animation scripts, GSAP, Lenis and Smooothy (MIT, by Federico Valla), are loaded from public servers and are not stored in this repository.

## Fish and deck footage
The HaulSight footage comes from the Fishnet Open Images Database (The Nature Conservancy), under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Our changed versions are shared under the same licence. The clip shown is trimmed: it is frames 3 to 23 of a 25-frame clip at 1280 pixels, played forwards and then backwards so that the loop doesn't jump. People are blurred in every frame. The boxes and names are the event pipeline's own results, drawn over the footage by the page.

The ten example pictures in the accuracy section are the frames already shown in `results/showcase/examples.jpg` and `examples_more.jpg`, remade one by one with the same people blurred. Credit: Fishnet, CC BY-SA 4.0. Cropped, boxes added, people blurred. See [Data, licence and credits](README.md#data-licence-and-credits) in the README.
