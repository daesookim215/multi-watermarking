# Watermark re-insertion and copy experiments

Run on the Linux GPU host with **`bash run.sh`**. Requires Python 3.12 with
`venv` support, Git, network access for installation/model downloads, and an
NVIDIA CUDA 12.8 compatible driver. No system-wide torch installation is needed.
The script creates `/root/.venvs/bigtech-wm`, installs the exact direct pins only
when its requirements SHA-256 marker is absent, and prints versions before model
loading. PyTorch/torchvision come from the official cu128 index. pip caching is
disabled to avoid retaining a second wheel copy. Upstream transitive dependencies
are resolved by pip; every installed package version and the VideoSeal Git commit
are recorded in the JSON for provenance. This is not a complete transitive lock.

Edit `scenario` in `config.yaml`, then use the same command:

| Scenario | Experiment |
| --- | --- |
| `baseline` | Each method separately; none, JPEG80, JPEG50, 256px resize/back, center crop retaining approximately 50% area, lossless RGB PNG round trip. Both decoders also see every unmarked original. |
| `overwrite_same` | TrustMark P1 followed by a different P2. Decode the final image and score against both payloads. |
| `cross_method` | TrustMark then VideoSeal, and VideoSeal then TrustMark. Decode both marks from each final image. |
| `copy_attack` | Mark donor i with TrustMark; estimate marked-minus-denoised using adaptive Wiener 5x5 or median 3x3 per channel. Transfer to unmarked target (i+1) mod n with strengths 1, 2, 3 and target local-standard-deviation weighting. Include unmarked target controls. |

Defaults select the first 200 image filenames in sorted order from
`/root/data/coco/val2017`. Fewer images cause an error. Preparation is an integer
center-square crop followed by Lanczos resize to 512x512 RGB. Image symlinks are
excluded. The dataset is read in place, one source/target pair at a time; no
dataset copies or intermediate image files are made. Each image uses independent
seed-derived random messages. `n_images` must be at least 3 for three examples
and distinct copy targets. The code does not access `/root/data/wm_r1` or job
lock files. Output must remain within this repository and outside the dataset.

Inference uses batch size one, evaluation/inference mode, no cuDNN autotuning,
a 6 GB PyTorch allocator cap, and a 64 MiB cuDNN workspace setting. These leave
headroom below 8 GB for the CUDA context/libraries. Only the current process is
configured; the shared GPU is never reset or exclusively reserved. JSON records
peak torch allocated/reserved memory (not total process GPU memory). The actual
total peak on an RTX 5090 has not been measured locally. Weights download on
first use: TrustMark into its installed package, VideoSeal into `ckpts/`.
Overwrite/copy do not load VideoSeal weights.

Metrics are detection rate, exact whole-message match rate, mean per-image bit
accuracy, and PSNR in dB. TrustMark uses variant Q, BCH_5, the maximum 61-bit
payload, default strength 1.0, and its native ECC detection flag. If no bits are
returned, bit accuracy is null and excluded from its mean; the output also gives
the number of scored/empty decodes and mean compared bits. Partial outputs are
compared over the returned prefix up to the reference length. Whole-message
match requires the exact payload length and all matching bits, including when
the detection flag is false; missing output is a mismatch. Detection is reported
separately. PSNR compares the final image with its original; baseline `none`
is marked-vs-original PSNR. Infinite PSNR is represented by null plus an explicit
infinity count, so JSON contains no nonstandard Infinity/NaN values.

**VideoSeal detection needs a convention.** The default released model is
VideoSeal v1.0, 256 bits, loaded with `videoseal.load("videoseal")`. Calls explicitly
use `is_video=False`. The official README decodes `preds[1:] > 0`; channel 0 is
documented as unused in the upstream TorchScript guide. There is no documented,
calibrated presence threshold. The wrapper therefore returns the raw channel-0
score, decoded bits, and `detected=None`. By default this experiment reports
known-message verification as `detection_rate`: the binomial upper-tail probability
of at least as many correct bits under independent fair random bits must be
at most `1e-6`. Unmarked originals use independent seed-assigned messages as the
control. This is an experiment-level test, not an official VideoSeal detector;
its false-detection rate is not equivalent to TrustMark's blind ECC false rate.
`api_detection_rate` remains null for VideoSeal. Set `videoseal.detection` to
`score_only` to leave its presence/false-detection rates null while retaining raw
scores and recovery metrics. No reference payload is used in the copy estimator.

Outputs (replaced on the next run; use a different `output_dir` to retain runs):

- `outputs/results.json`: aggregates, effective configuration, conventions,
  selected filenames, package versions/VideoSeal commit, payload lengths, and
  memory statistics. Aggregate groups are condition/method/reference.
- `outputs/per_image.csv`: one decoder/reference observation per row, with
  payloads, decoded bits, flags, scores, accuracy, PSNR, and source/target filenames.
- `outputs/examples/000` through `002`: three representative PNG sets. Each has
  original, marked, attacked/forged, and absolute RGB difference x10. Baseline
  includes both methods at JPEG80; cross includes both orders; copy includes both
  estimators at strength 2 and the donor original. In copy sets, `original` is the
  target and `marked` is the donor, so they intentionally depict different images.
- The final log line is `RESULT_JSON ` followed by compact aggregate JSON.

The PNG round trip is a lossless positive control, not a physical screenshot.
The copy residual contains image texture/denoising errors as well as watermark
energy; interpret transfer results with the unmarked control and donor/target
differences in mind. The perceptual weighting formula is documented in
`attacks.py` and `results.json`.

API references checked for this implementation:

- [TrustMark configuration and 61-bit BCH_5 capacity](https://github.com/adobe/trustmark/blob/main/python/CONFIG.md)
- [TrustMark encode/decode/schemaCapacity API](https://github.com/adobe/trustmark/blob/main/python/trustmark/trustmark.py)
- [TrustMark 0.9.2 package](https://pypi.org/project/trustmark/0.9.2/)
- [Pinned VideoSeal README](https://github.com/facebookresearch/videoseal/blob/870ca7fb33578b90f14c602016b6c2788096226e/README.md)
- [Pinned VideoSeal image-mode API](https://github.com/facebookresearch/videoseal/blob/870ca7fb33578b90f14c602016b6c2788096226e/videoseal/models/videoseal.py)
- [VideoSeal output-channel semantics](https://github.com/facebookresearch/videoseal/blob/870ca7fb33578b90f14c602016b6c2788096226e/docs/torchscript.md)

Local syntax check (no model packages required):

```bash
python3 -m py_compile main.py settings.py images.py attacks.py wm.py runtime.py metrics.py scenarios.py errors.py
bash -n run.sh
```

The APIs and release artifacts were checked against public sources. Full pip
resolution, checkpoint downloads, numerical model inference, and RTX 5090 memory
usage still require execution on the remote host; syntax checks do not verify
them. No commits are made by these scripts.
