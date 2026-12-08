# Cobb angle measurement API: what it does and what to expect

**Status:** research prototype, December 2026. It is not a medical device. Every result needs review by a qualified clinician before it is used for a patient.

This document is for the people who will review and deploy the service. Deployment steps and the API reference are in [README.md](README.md).

## What it achieves

- **Input and output:** you send one frontal spine X-ray. You get back the upper (thoracic) and lower (lumbar) Cobb angles, the vertebrae and lines each angle was measured from, and a flag that says whether a person should check the result.
- **Self-hosted:** it runs entirely on your own server, on CPU, with no call to any outside service. Images are processed in memory and are not stored.
- **Speed:** about 13–15 seconds per image.
- **Accuracy on good films:** each angle is on average 4–5° from a specialist's label. Two clinicians measuring the same film typically differ by 3–5°.

## How it works

Two small neural networks find the spine, and conventional geometry turns what they find into angles. No general-purpose language model is involved.

1. A spine-line model finds the spine and the image is cropped to it.
2. A corner model marks the four corners of each of 17 vertebrae (T1 to L5). This is repeated six times with small variations and the middle result is kept.
3. Geometry code finds the most tilted vertebrae at the two ends of each curve and measures the angle between them. That is the Cobb angle, reported for the upper and the lower curve.
4. A second, independent angle is computed from the spine line alone.
5. The two estimates are compared and plausibility checks are run. If anything looks off, the result is flagged for review, with the reasons in plain words.

The models were trained on publicly available, expert-labelled research X-rays.

## What to expect

### Accuracy

Error is the difference between the service's angle and the label of the same curve.

| Test material | Films | Upper curve, mean error | Lower curve, mean error | Both angles within 10° | Both angles within 5° |
|---|---|---|---|---|---|
| Standard frontal films, good quality | 118 | 4.5° | 4.6° | 88% | 36% |
| The same films with simulated blur, noise, low contrast and phone-photo effects | 660 | 5.0° | 4.6° | 83% | not computed |
| Full-length films (head to pelvis) | 98 | 5.5° | 5.0° | 80% | 35% |
| Computer-generated films (stress test) | 3,991 | 5.0° | 5.6° | 77% | 43% |

On the standard films, 95% of upper-curve readings were within 9° of the label and 95% of lower-curve readings within 11°. The worst single miss was 22°.

Counted per curve instead of per film (upper and lower separately), 93.8% of the labelled curves on the 118 standard films are within 10°.

### Phone photos of a film

A colour photo of a film (on a lightbox, against a window, or on a monitor) takes a separate path: the film is located in the photo, tilt and rotation are removed, the lighting is evened out, and a corner model trained with photo effects does the measuring. Grey X-ray images are not affected.

Measured on 216 simulated photos that played no part in tuning. We have not yet measured a real phone photo.

| | First version | Now |
|---|---|---|
| Labelled curves within 10° | 47.6% | 79.8% |
| Both angles within 10° | 31.9% | 68.5% |
| Labelled curves within 10°, easy / medium / hard photos | 66% / 48% / 30% | 86% / 79% / 74% |

- **Photos are clearly less accurate than clean films.** Well-framed photos with little tilt and glare do much better than the rest.
- **Review flag on photos:** 75% of photo results are flagged. Of the unflagged ones, 87% were within 10°, so an unflagged photo result still needs a look. Making the flag more selective is the next piece of work.
- **Small or heavily compressed images:** `photo=always` sends every image through the photo path. On 40 labelled test films shrunk and compressed to web quality, 92% of curves were within 10° this way (91% on the standard path), and 4 of 5 curves of 60° or more were within 10° (none on the standard path). On high-resolution films the standard path remains more accurate, so it is not the default.
- **Figures with several pictures:** the first picture is measured and the result says so.
- **Partly visible spines:** the flag reasons say when the spine runs off an edge of the image.
- **Send the original colour photo.** A photo converted to grey before upload is treated as a clean X-ray and skips this path.
- **For a good photo:** fill the frame with the film, hold the phone parallel to it, and avoid reflections.
- A photo takes about 6 seconds on 2 CPU threads.

### Where it is weaker

- **Severe curves are read too low.** On the 16 standard films with a curve of 60° or more, readings were 4° low on average. In the stress test, upper curves of 60° or more (113 cases) were read 16° low on average.
- **Small, blurry images of severe curves can be badly wrong.** On 300 deliberately extreme test cases (curves of 60–100° on images 250–300 pixels wide, blurred), only 27% had both angles within 10°. The films the service was tested on are mostly 1,000–3,000 pixels tall; send the original film, not a thumbnail or screenshot.
- **Vertebra names can be off by one level** in a third of standard films and nearly half of full-length films. The angle is affected much less than the name.
- **A mild second curve is sometimes not reported**, or a curve is reported where the label has none.

### The review flag

A result is flagged when the corner model was unsure, when the vertebrae it found look implausible, when the six repeated passes disagree, or when the two methods differ by more than 10°. The angles are still returned; the flag is advice to your application.

| Test material | Flagged for review | Not flagged | Not flagged but wrong by more than 10° |
|---|---|---|---|
| Standard films | 46% | 64 | 6 |
| Same films, degraded | 69% | 203 | 2 |
| Full-length films | 92% | 8 | 0 |

- **A flag does not mean the result is wrong.** Most flagged results on full-length films were within 10°.
- **No flag does not mean it is right.** On standard films about 1 unflagged result in 11 was off by more than 10°.

### Speed and resources

- About 13–15 seconds per image and about 465 MB of memory, with 2 CPU threads.
- This was measured in a container on an ARM machine. It has not yet been measured on an x86 server.
- Requests are processed one at a time by default; extra requests wait in a short queue.

## How we suggest using it

- **Keep a clinician in the loop.** Show every result with its drawn lines. Treat an unflagged result as "probably fine, glance at it" and a flagged one as "check and correct".
- **Send the best image you have**, ideally the original export of the film.
- **Do not base treatment decisions on an unreviewed number.**

## Experimental: severe-curve mode

Setting `SPINECOBB_STRAIGHTEN=1` turns on a step that straightens the image along the spine line before the corner model runs. It is off by default and is for evaluation only.

- On 150 extreme test cases that played no part in tuning it, the share with both angles within 10° rose from 29% to 67%.
- On the computer-generated stress test it made results much worse (77% down to 36%), because the spine-line model misread that image style and the step followed a wrong line.

## Status and next steps

- **Prototype, not a certified product.** Clinical use in the EU requires certification as a medical device.
- **Retraining before commercial or clinical use.** The current models should be retrained and validated on films the operator has the rights to. That is also the main route to better results on severe curves and poor-quality images.
- **Not yet verified:** the container build and the timing on an x86 server, memory use with the third model loaded, and any real phone photo.
- **What would help most:** a few hundred of your own films, including the difficult ones, each with a specialist's reading.
