# Cobb angle measurement API: what it does and what to expect

**Status:** research prototype, version 3.0, 8 December 2026. It is not a medical device. Every result needs review by a qualified clinician before it is used for a patient.

This document is for the people who review and deploy the service. Deployment steps and the API reference are in [README.md](README.md); the list of changes per version is in [CHANGELOG.md](CHANGELOG.md).

## What it achieves

- **Input and output:** you send one frontal spine X-ray, or a phone photo of one. You get back the upper (thoracic) and lower (lumbar) Cobb angles, the vertebrae and lines each angle was measured from, the tilt of every vertebra, and a confidence level.
- **Self-hosted:** it runs entirely on your own server, on CPU, with no call to any outside service. Images are processed in memory and are not stored.
- **Speed:** about 18 seconds per image with the default settings, about 6 seconds in the lighter single-model mode.
- **Accuracy on good films:** about 95% of curves are within 10° of the labelled angle.

## How it works

Small neural networks find the spine, and conventional geometry turns what they find into angles. No general-purpose language model is involved.

1. **Photos only:** if the upload is a colour photo of a film, the film is located in the photo, tilt and rotation are removed, and the lighting is evened out.
2. A spine-line model finds the spine and the image is cropped to it.
3. Three corner models, each trained differently, mark the four corners of each of 17 vertebrae (T1 to L5). Each runs six times with small variations.
4. Geometry code finds the most tilted vertebrae at the two ends of each curve and measures the angle between them. That is the Cobb angle. The reported angle for each curve is the middle one of the three models' answers.
5. A second, independent angle is computed from the spine line alone.
6. Plausibility checks are run, and the spread between the three models gives a confidence level: high, medium or low.

The models were trained on publicly available, expert-labelled research X-rays.

## What to expect

### Accuracy

Three ways of counting, from loosest to strictest:

- **Curves within 10°:** share of labelled curves whose reported angle is within 10°.
- **Both angles within 10°:** share of films where the upper and the lower angle are both within 10°.
- **Strict:** a curve counts only if its angle is within 10° and its two end vertebrae are within two levels in total of the labelled ones.

Each cell shows version 2.2 → version 3.0.

| Test material | Curves within 10° | Both angles within 10° | Strict |
|---|---|---|---|
| Standard films, good quality (118) | 93.8% → 94.7% | 88.1% → 90.7% | 75.8% → 81.5% |
| Full-length films never used in development (27) | 94.3% → 96.2% | 92.6% → 96.3% | 73.6% → 77.4% |
| Test films shrunk to about 400×1000 px and compressed | 91.1% → 93.2% | 82.6% → 86.8% | 70.0% → 75.7% |
| Simulated phone photos of films (216) | 79.8% → 82.1% | 68.5% → 73.1% | 59.8% → 58.3% |

All rows are images that played no part in tuning. The first released version scored 47.6% of curves within 10° on the same phone photos. We have not measured a real phone photo; the photos are simulated (lightbox, window or monitor, with tilt, rotation, glare, uneven light and background).

### Why the strict score is lower, and what to do about it

The service reports each curve between its most tilted vertebrae. A clinician often picks end vertebrae one level away, and the angle between those can differ by several degrees. Vertebra names can also be off by one level, most often on head-to-pelvis films.

If your reference measurements name the end vertebrae, compare like with like: every vertebra in the response carries the tilt of its upper and lower endplate, and the angle between any two vertebrae is the difference of two tilts. The README has the formula and an example script. The same feature lets a person pick the vertebrae in your app and get the angle at once.

### Phone photos of a film

- **Well-framed photos do much better.** Fill the frame with the film, hold the phone parallel to it, and avoid reflections.
- **Send the original colour photo.** A photo converted to grey before upload is treated as an X-ray image and skips the photo steps.
- **Small or heavily compressed images:** `photo=always` sends every image through the photo path. On web-quality images it reads large curves better; on high-resolution films the standard path is more accurate, so it is not the default.
- **Figures with several pictures:** the first picture is measured and the result says so.

### Where it is weaker

- **Large curves are read too low.** On standard films with a curve of 60° or more, readings are about 4° low on average, and more on poor images. On deliberately extreme test cases (60–100° curves on small blurred images) only about half the curves are within 10°.
- **Head-to-pelvis films:** the vertebra count sometimes starts in the neck, which shifts every name.
- **Partly visible spines, implants and braces** were not part of the test material. When the spine runs off an edge of the image, the confidence reasons say so.
- **Images that are not X-rays** are not rejected yet.

### Confidence

Each result has two signals.

**The level** comes from how far the three models disagree.

| Test material | High: share / right | Medium: share / right | Low: share / right |
|---|---|---|---|
| Standard films (118) | 24% / 100% | 58% / 87% | 19% / 91% |
| Full-length films (27) | 11% / 100% | 74% / 95% | 15% / 100% |
| Small compressed films | 22% / 94% | 56% / 89% | 22% / 75% |
| Simulated phone photos | 12% / 96% | 44% / 82% | 44% / 58% |
| Real web images, no labels (81) | 5% | 12–40% | 55–83% |

"Right" means both angles within 10°.

- **High** is reliably right where it occurs, but few results reach it, and very few on real web images.
- **Low** is a real warning on photos and small images. On good films it does not separate right from wrong.

**The yes/no review flag** is the same as in earlier versions and is raised by the plausibility checks. It is cautious: on small web images it is raised on almost every result, so for those the level is the more useful signal. On standard films, 4 of the unflagged results were wrong by more than 10° (6 in version 2.2).

Neither signal reaches the point where an unflagged result can go out unchecked.

### Speed and resources

| Mode | Time per image | Peak memory |
|---|---|---|
| Default (three corner models) | about 18 s | about 1.1 GB |
| `SPINECOBB_COMMITTEE=0` (one corner model) | about 6 s | about 0.8 GB |

Measured with 2 CPU threads on an Apple laptop, outside a container. The README has the container figures. An x86 server has not been measured.

## How we suggest using it

- **Keep a clinician in the loop.** Show every result with its drawn lines.
- **Use the level to decide how loudly to warn:** nothing for high, a light hint for medium, a clear warning for low.
- **Let the person adjust the end vertebrae** and recompute the angle from the tilts.
- **Do not base treatment decisions on an unreviewed number.**

## Status and next steps

- **Prototype, not a certified product.** Clinical use in the EU requires certification as a medical device.
- **What limits it now:** every model was trained on the same few hundred research films. Further training on simulated variations of those films stopped helping on real films, so the next real gain needs new labelled images, above all from the kind of pictures your users send.
- **Not yet verified:** timing on an x86 server, and any real phone photo.
