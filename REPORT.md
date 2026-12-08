# Cobb angle measurement API: what it does and what to expect

**Status:** research prototype, version 3.2, 8 December 2026. It is not a medical device. Every result needs review by a qualified clinician before it is used for a patient.

This document is for the people who review and deploy the service. Deployment steps and the API reference are in [README.md](README.md); the list of changes per version is in [CHANGELOG.md](CHANGELOG.md).

## What it achieves

- **Input and output:** you send one frontal spine X-ray, or a phone photo of one. You get back the upper (thoracic) and lower (lumbar) Cobb angles, the vertebrae and lines each angle was measured from, the tilt of every vertebra, and a confidence level.
- **Self-hosted:** it runs entirely on your own server, on CPU, with no call to any outside service. Images are processed in memory and are not stored.
- **Speed:** about 8–16 seconds per image on an x86 server with 2 vCPUs and 14–30 seconds with 1 vCPU, depending on the processor. The lighter single-model mode takes about a third of that.
- **Accuracy on good films:** about 95% of curves are within 10° of the labelled angle.

## How it works

Small neural networks find the spine, and conventional geometry turns what they find into angles. No general-purpose language model is involved.

1. **Photos only:** if the upload is a colour photo of a film, the film is located in the photo, tilt and rotation are removed, and the lighting is evened out.
2. A spine-line model finds the spine and the image is cropped to it.
3. Three corner models, each trained differently, mark the four corners of each of 17 vertebrae (T1 to L5). Each runs six times with small variations.
4. Geometry code finds the most tilted vertebrae at the two ends of each curve and measures the angle between them. That is the Cobb angle.
5. A second, independent angle is computed from the spine line alone.
6. One of the three models' answers is reported for each curve (see below), and the response says which.
7. Plausibility checks are run, and the spread between the three models gives a confidence level for the image and for each curve: high, medium or low.

### Which answer is reported

- **Films:** the middle one of the three models' answers.
- **Photo path** (phone photos, and any image sent with `photo=always`): the photo model's own answer. Version 3.0 reported the middle of three here too; on real images tested by a user of the service the photo model alone was right clearly more often, so 3.1 goes back to it.
- **Large curves on films:** when the three models disagree by more than 5° and the spine line shows a curve of at least 45°, the highest of the three answers is reported. Most models read large curves too low, and the middle of three then discards the one that read the curve right.
- **Large curves on the photo path:** the rule is off by default since 3.2. On real images tested by a user of the service it hurt as often as it helped, with some large over-readings. The response still says when its condition holds (`confidence.large_curve_suspected`), so an app can warn that the curve may be large without trusting a number.

All three models run in every case, so the confidence level is the same whichever answer is reported. `angle_source` and `SPINECOBB_SEVERE_RULE` change these choices; the README has the details.

The models were trained on publicly available, expert-labelled research X-rays.

## What to expect

### Accuracy

Three ways of counting, from loosest to strictest:

- **Curves within 10°:** share of labelled curves whose reported angle is within 10°.
- **Both angles within 10°:** share of films where the upper and the lower angle are both within 10°.
- **Strict:** a curve counts only if its angle is within 10° and its two end vertebrae are within two levels in total of the labelled ones.

Version 3.2, default settings.

| Test material | Curves within 10° | Both angles within 10° | Strict |
|---|---|---|---|
| Standard films, good quality (118) | 94.7% | 89.8% | 81.5% |
| Full-length films never used in development (27) | 96.2% | 96.3% | 77.4% |
| Test films shrunk to about 400×1000 px and compressed (144) | 94.3% | 88.2% | 77.1% |
| The same small films sent with `photo=always` (144) | 90.7% | 81.9% | not measured |
| Extreme cases: 60–100° curves on small blurred images (150) | 68.5% | 47.3% | 61.4% |
| Simulated phone photos of films (216) | 79.8% | 68.5% | 59.8% |

All rows are images that played no part in tuning.

- **Films are unchanged from 3.1.** Nothing in 3.2 changes the reported angle on the standard path.
- **Photo path:** the two photo-path rows are the photo model's own answer, as in version 2.2. Version 3.0 (middle of three) scored 82.1% and 3.1 (large-curve rule on) 81.0% of curves within 10° on these simulated photos. Both scored worse than the photo model alone on a user's real images, and where simulated and real images disagree we follow the real ones. Our photos are simulated (lightbox, window or monitor, with tilt, rotation, glare, uneven light and background); we have not measured a real phone photo ourselves.
- **Small films score higher on the standard path than with `photo=always` here.** A user's test on small real images found the opposite, so this bench does not settle which path suits small real images.

### Why the strict score is lower, and what to do about it

The service reports each curve between its most tilted vertebrae. A clinician often picks end vertebrae one level away, and the angle between those can differ by several degrees. Vertebra names can also be off by one level, most often on head-to-pelvis films.

If your reference measurements name the end vertebrae, compare like with like: every vertebra in the response carries the tilt of its upper and lower endplate, and the angle between any two vertebrae is the difference of two tilts. The README has the formula and an example script. The same feature lets a person pick the vertebrae in your app and get the angle at once.

### Phone photos of a film

- **Well-framed photos do much better.** Fill the frame with the film, hold the phone parallel to it, and avoid reflections.
- **Send the original colour photo.** A photo converted to grey before upload is treated as an X-ray image and skips the photo steps.
- **Small or heavily compressed images:** `photo=always` sends every image through the photo path. On web-quality images it reads large curves better; on high-resolution films the standard path is more accurate, so it is not the default.
- **Figures with several pictures:** the first picture is measured and the result says so.

### Where it is weaker

- **Large curves are read too low.** On standard films with a curve of 60° or more, readings are about 2–4° low on average. On the extreme test cases such curves are read 11° low on average, and about two thirds of curves are within 10°. When all three models read low together, the large-curve rule cannot help.
- **Small real images with large curves are the weakest case.** A user's test found errors of 10–30° in both directions there. Our own small test films are shrunk copies of good films and do not reproduce this, so we cannot measure progress on it ourselves; it needs labelled real images of that kind.
- **The large-curve rule can over-read.** On our test sets it chose 2 over-readings (more than 10° above the label) among 134 curves on the extreme cases and none on standard films (15 curves) or small films (24). On real images through the photo path it was no better than leaving it off, which is why it is off there. The response marks every curve the rule chose.
- **Head-to-pelvis films:** the vertebra count sometimes starts in the neck, which shifts every name.
- **Partly visible spines, implants and braces** were not part of the test material. When the spine runs off an edge of the image, the confidence reasons say so.
- **Images that are not X-rays** are not rejected yet.

### Confidence

Each result has two signals.

**The level** comes from how far the three models disagree. It exists per image (`confidence.level`, unchanged) and, since 3.2, per curve (`confidence.curve_level`). The image level is set by the worse of the two curves, so one disputed curve used to pull the other down with it. The curve level looks at each curve's own disagreement, as long as the other curve is not badly disputed.

Each cell shows the share of curves at medium or high, then the share of those within 10° of the label.

| Test material | Image level | Curve level (new) |
|---|---|---|
| Standard films (held-out half, 71) | 83% / 97% | 89% / 97% |
| Full-length films (27) | 85% / 96% | 92% / 96% |
| Small compressed films (144) | 78% / 95% | 86% / 95% |
| Small compressed films, `photo=always` (144) | 82% / 93% | 87% / 92% |
| Simulated phone photos (216) | 56% / 91% | 64% / 90% |
| Extreme cases (150) | 48% / 71% | 57% / 72% |
| Real web images, no labels (81) | 19–45% | 26–54% |

- **The curve level shows 5–10 points more curves** at medium or high. Accuracy among them is the same within one point; the two small losses are on the photo-path rows.
- **"High" is the same under both.** It covers 6–31% of curves and was right for 95–100% of them, except on the extreme cases (89%).
- **Low** is a real warning on photos and small images. On good films it does not separate right from wrong.
- **On extreme curves no level is safe.** Only about seven in ten curves at medium or high are right there.
- **Real web images:** only the shares could be measured, because these images have no labels. A user's test with the image level found 38 of 39 curves right at medium or high on real images; whether that holds for the extra curves the curve level lets through is not yet measured.

**The yes/no review flag** is the same as in earlier versions and is raised by the plausibility checks. It is cautious: on small web images it is raised on almost every result, so for those the level is the more useful signal. On standard films, 4 of the unflagged results were wrong by more than 10°, as in 3.0.

Neither signal reaches the point where an unflagged result can go out unchecked.

### Speed and resources

Time per image:

| Where | Default (three corner models) | `SPINECOBB_COMMITTEE=0` (one corner model) |
|---|---|---|
| x86-64 server, 2 vCPUs | 8–16 s | 3–5 s |
| x86-64 server, 1 vCPU | 14–30 s | 5–10 s |
| Apple laptop, 2 threads | about 18 s | about 6 s |

- **The x86 figures** come from GitHub's hosted x86-64 machines with the container capped to 1 or 2 CPUs. Three runs landed on three different processors, and the slowest took twice as long as the fastest. No managed platform such as Google Cloud Run was measured; its processors may be slower.
- **Memory:** about 1.1 GB at peak in the default mode and 0.7 GB with one corner model. Give the container at least 2 GiB, or 1 GiB with one corner model.
- **Start-up:** 2–5 seconds once the image is on the machine. Pulling the 1.2 GB image comes on top when a platform starts containers on demand.
- **With 1 vCPU, set the thread count to 1.** The README has the settings.
- **The one-model mode has no confidence level,** because the level comes from the three models disagreeing.

## How we suggest using it

- **Keep a clinician in the loop.** Show every result with its drawn lines.
- **Use the level to decide what to show:** the angle as a suggestion at high and medium; at low, a clear warning or no suggestion at all, with the person measuring by hand. `confidence.curve_level` decides this per curve and shows more curves; `confidence.level` is the more cautious choice.
- **Treat a large-curve hint as a hint,** not as a settled number: `confidence.large_curve_suspected`, or a curve whose `source.selection` is `"highest"`.
- **Let the person adjust the end vertebrae** and recompute the angle from the tilts.
- **Do not base treatment decisions on an unreviewed number.**

## Status and next steps

- **Prototype, not a certified product.** Clinical use in the EU requires certification as a medical device.
- **What limits it now:** every model was trained on the same few hundred research films. Further training on simulated variations of those films stopped helping on real films, so the next real gain needs new labelled images, above all from the kind of pictures your users send.
- **Not yet verified:** timing on a managed platform, any real phone photo, and the per-curve level on labelled real images.
