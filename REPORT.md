# Cobb angle measurement API: what it does and what to expect

**Status:** research prototype, version 3.1, 8 December 2026. It is not a medical device. Every result needs review by a qualified clinician before it is used for a patient.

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
4. Geometry code finds the most tilted vertebrae at the two ends of each curve and measures the angle between them. That is the Cobb angle.
5. A second, independent angle is computed from the spine line alone.
6. One of the three models' answers is reported for each curve (see below), and the response says which.
7. Plausibility checks are run, and the spread between the three models gives a confidence level: high, medium or low.

### Which answer is reported

- **Films:** the middle one of the three models' answers.
- **Photo path** (phone photos, and any image sent with `photo=always`): the photo model's own answer. Version 3.0 reported the middle of three here too; on real images tested by a user of the service the photo model alone was right clearly more often, so 3.1 goes back to it.
- **Large curves, both paths:** when the three models disagree by more than 5° and the spine line shows a curve of at least 45° (50° on the photo path), the highest of the three answers is reported. Most models read large curves too low, and the middle of three then discards the one that read the curve right.

All three models run in every case, so the confidence level is the same whichever answer is reported. `angle_source` and `SPINECOBB_SEVERE_RULE` change these choices; the README has the details.

The models were trained on publicly available, expert-labelled research X-rays.

## What to expect

### Accuracy

Three ways of counting, from loosest to strictest:

- **Curves within 10°:** share of labelled curves whose reported angle is within 10°.
- **Both angles within 10°:** share of films where the upper and the lower angle are both within 10°.
- **Strict:** a curve counts only if its angle is within 10° and its two end vertebrae are within two levels in total of the labelled ones.

Each cell shows version 3.0 → version 3.1.

| Test material | Curves within 10° | Both angles within 10° | Strict |
|---|---|---|---|
| Standard films, good quality (118) | 94.7% → 94.7% | 90.7% → 89.8% | 81.5% → 81.5% |
| Full-length films never used in development (27) | 96.2% → 96.2% | 96.3% → 96.3% | 77.4% → 77.4% |
| Test films shrunk to about 400×1000 px and compressed (144) | 93.2% → 94.3% | 86.8% → 88.2% | 75.7% → 77.1% |
| Extreme cases: 60–100° curves on small blurred images (150) | 56.0% → 68.5% | 34.0% → 47.3% | 49.3% → 61.4% |
| Simulated phone photos of films (216) | 82.1% → 81.0% | 73.1% → 68.1% | 58.3% → 60.5% |

All rows are images that played no part in tuning. Version 2.2 scored 93.8%, 94.3%, 91.1% and 79.8% of curves within 10° on the standard films, full-length films, small films and phone photos.

- **Phone photos score lower here than in 3.0 on two of the three measures.** That is the cost of reporting the photo model's own answer on the photo path. Our photos are simulated (lightbox, window or monitor, with tilt, rotation, glare, uneven light and background); the real images that motivated the change pointed the other way, and where the two disagree we follow the real ones. We have not measured a real phone photo ourselves.
- **Standard films:** one film of 118 moved from "both within 10°" to "one within 10°"; no single curve got worse by enough to cross 10°.
- **The 3.0 figure for the extreme cases** was computed from the stored answers of the three models, not from a separate 3.0 run.

### Why the strict score is lower, and what to do about it

The service reports each curve between its most tilted vertebrae. A clinician often picks end vertebrae one level away, and the angle between those can differ by several degrees. Vertebra names can also be off by one level, most often on head-to-pelvis films.

If your reference measurements name the end vertebrae, compare like with like: every vertebra in the response carries the tilt of its upper and lower endplate, and the angle between any two vertebrae is the difference of two tilts. The README has the formula and an example script. The same feature lets a person pick the vertebrae in your app and get the angle at once.

### Phone photos of a film

- **Well-framed photos do much better.** Fill the frame with the film, hold the phone parallel to it, and avoid reflections.
- **Send the original colour photo.** A photo converted to grey before upload is treated as an X-ray image and skips the photo steps.
- **Small or heavily compressed images:** `photo=always` sends every image through the photo path. On web-quality images it reads large curves better; on high-resolution films the standard path is more accurate, so it is not the default.
- **Figures with several pictures:** the first picture is measured and the result says so.

### Where it is weaker

- **Large curves are still read too low, less than before.** On standard films with a curve of 60° or more, readings are about 2–4° low on average. On the extreme test cases the average under-reading of such curves fell from 15° to 11°, and about two thirds of curves are now within 10°. When all three models read low together, the large-curve rule cannot help.
- **The large-curve rule can over-read.** Of the curves it chose, the reading was more than 10° above the label for 8 of 51 on simulated phone photos and 2 of 134 on the extreme cases; none on standard films (15 curves) or small films (24). We could not reproduce over-readings of large curves on small real images that a user reported, so this needs checking on real images, in both directions. The response marks every curve the rule chose.
- **Head-to-pelvis films:** the vertebra count sometimes starts in the neck, which shifts every name.
- **Partly visible spines, implants and braces** were not part of the test material. When the spine runs off an edge of the image, the confidence reasons say so.
- **Images that are not X-rays** are not rejected yet.

### Confidence

Each result has two signals.

**The level** comes from how far the three models disagree.

| Test material | High: share / right | Medium: share / right | Low: share / right |
|---|---|---|---|
| Standard films (118) | 24% / 100% | 58% / 87% | 19% / 86% |
| Full-length films (27) | 11% / 100% | 74% / 95% | 15% / 100% |
| Small compressed films (144) | 22% / 94% | 56% / 90% | 22% / 78% |
| Simulated phone photos (216) | 12% / 96% | 44% / 79% | 44% / 50% |
| Extreme cases (150) | 6% / 78% | 41% / 50% | 53% / 42% |
| Real web images, no labels (81) | 5% | 12–40% | 55–83% |

"Right" means both angles within 10°. The shares are the same as in 3.0, because the level depends only on how far the models disagree.

- **High** is reliably right where it occurs, but few results reach it, and very few on real web images.
- **Medium** is mostly right on films and small images, less so on phone photos.
- **Low** is a real warning on photos and small images. On good films it does not separate right from wrong.
- **On extreme curves no level is safe.** Even "high" was right for only 7 of 9 results there.

**The yes/no review flag** is the same as in earlier versions and is raised by the plausibility checks. It is cautious: on small web images it is raised on almost every result, so for those the level is the more useful signal. On standard films, 4 of the unflagged results were wrong by more than 10°, as in 3.0.

Neither signal reaches the point where an unflagged result can go out unchecked.

### Speed and resources

| Mode | Time per image | Peak memory |
|---|---|---|
| Default (three corner models) | about 18 s | about 1.1 GB |
| `SPINECOBB_COMMITTEE=0` (one corner model) | about 6 s | about 0.8 GB |

Measured with 2 CPU threads on an Apple laptop, outside a container. The README has the container figures. An x86 server has not been measured.

## How we suggest using it

- **Keep a clinician in the loop.** Show every result with its drawn lines.
- **Use the level to decide what to show:** the angle as a suggestion at high and medium; at low, a clear warning or no suggestion at all, with the person measuring by hand.
- **Treat a curve chosen by the large-curve rule as a hint that the curve is large,** not as a settled number. Its `source.selection` is `"highest"`.
- **Let the person adjust the end vertebrae** and recompute the angle from the tilts.
- **Do not base treatment decisions on an unreviewed number.**

## Status and next steps

- **Prototype, not a certified product.** Clinical use in the EU requires certification as a medical device.
- **What limits it now:** every model was trained on the same few hundred research films. Further training on simulated variations of those films stopped helping on real films, so the next real gain needs new labelled images, above all from the kind of pictures your users send.
- **Not yet verified:** timing on an x86 server, any real phone photo, and the large-curve rule on small real images.
