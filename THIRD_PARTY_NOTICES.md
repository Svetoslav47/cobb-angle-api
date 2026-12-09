# Third-party notices

## Vertebra-Landmark-Detection (MIT License)

Parts of this release are derived from the open-source project
Vertebra-Landmark-Detection:

- `spinecobb/model/codec.py`: pre-processing and heatmap decoding ported from the
  project's `pre_proc.py` (`processing_test`), `decoder.py` (`DecDecoder`) and
  `eval.py` (`Network.eval`).
- `spinecobb/model/detector.py`: runs that network and its output format
  (`hm`, `wh`, `reg`) through ONNX Runtime.
- `spinecobb/geometry.py`, function `aasce_cobb_angles`: a re-implementation of the
  angle formula in the project's `cobb_evaluate.py` (kept for comparison only; the
  service reports the angles from `measure_curves`).
- Training tools in `training/` (not part of the service or the Docker image):
  - `training/cobbtrain/landmark_net.py`: the project's network (`models/spinal_net.py`,
    `dec_net.py`, `model_parts.py`, `resnet.py`), trimmed to ResNet34 and the decoder,
    with module names kept so the published checkpoint loads;
  - `training/cobbtrain/train/augment.py`: the project's training augmentation
    (`transform.py`, `pre_proc.py` `processing_train`), with an added degradation step;
  - `training/cobbtrain/train/targets.py`: target generation (`draw_gaussian.py`,
    `pre_proc.py` `generate_ground_truth` and `rearrange_pts`);
  - `training/cobbtrain/train/losses.py`: the training losses (`loss.py`);
  - `training/cobbtrain/train/dataset.py`: dataset structure (`dataset.py`
    `BaseDataset`, `train.py` collater).
- The four corner models in `weights/` all have the project's network
  architecture:
  - `weights/landmark_upstream.onnx`: the project's published weights, converted
    to ONNX without further training;
  - `weights/landmark.onnx`, `weights/landmark_alt.onnx` and
    `weights/landmark_photo.onnx`: each exported to ONNX after further training
    of the published weights (`landmark_photo.onnx` is used for photos of a
    film).

The licence of that project follows in full:

```
MIT License

Copyright (c) 2020 yijingru

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Acknowledgements

The corner-detection method is described in:

- Yi J., Wu P., Huang Q., Qu H., Metaxas D. N. (2020). Vertebra-focused landmark
  detection for scoliosis assessment. IEEE International Symposium on Biomedical
  Imaging (ISBI).

The models were trained on publicly available research radiographs. Their
providers ask that work using them cite:

- Wu H., Bailey C., Rasoulinejad P., Li S. (2017). Automatic landmark estimation
  for adolescent idiopathic scoliosis assessment using BoostNet. Medical Image
  Computing and Computer Assisted Intervention (MICCAI), 127-135.

## Run-time dependencies

Installed by `requirements.txt` (direct dependencies, pinned). Licences as declared
in each installed package's metadata (`License` / `License-Expression` field or
licence classifier), read from a fresh virtual environment built from
`requirements.txt`.

| Package | Version | Licence |
|---|---|---|
| onnxruntime | 1.19.2 | MIT |
| numpy | 2.0.2 | BSD-3-Clause |
| scipy | 1.13.1 | BSD-3-Clause |
| opencv-python-headless | 5.1.0.95 | Apache-2.0 (the wheel bundles further libraries; see `cv2/LICENSE-3RD-PARTY.txt` in the installed package) |
| pillow | 11.3.0 | MIT-CMU |
| pydicom | 2.4.4 | MIT |
| fastapi | 0.128.8 | MIT |
| starlette | 0.49.3 | BSD-3-Clause |
| uvicorn[standard] | 0.39.0 | BSD-3-Clause |
| python-multipart | 0.0.20 | Apache-2.0 |

Transitive dependencies pulled in by the packages above (versions are not pinned
and may differ between Python versions):

| Package | Licence |
|---|---|
| pydantic, pydantic-core, typing-inspection, annotated-types, annotated-doc | MIT |
| anyio, h11, httptools, PyYAML, watchfiles, exceptiongroup | MIT |
| uvloop | MIT or Apache-2.0 |
| websockets, python-dotenv, idna, click | BSD-3-Clause |
| typing-extensions | PSF-2.0 |
| coloredlogs, humanfriendly | MIT |
| flatbuffers | Apache-2.0 |
| protobuf | BSD-3-Clause |
| packaging | Apache-2.0 OR BSD-2-Clause |
| sympy, mpmath | BSD-3-Clause |

The Docker image is based on `python:3.11-slim` (Debian) and adds the Debian package
`libgomp1` (GCC runtime library, GPL-3.0 with the GCC Runtime Library Exception).
