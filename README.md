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
| `fair` (default) | Common raw-bit verification at two alpha levels, selectable default/matched quality, 39 attack conditions, independent unmarked controls and 95% confidence intervals. |
| `baseline` | Each method separately; none, JPEG80, JPEG50, 256px resize/back, center crop retaining approximately 50% area, lossless RGB PNG round trip. Both decoders also see every unmarked original. |
| `overwrite_same` | TrustMark P1 followed by a different P2. Decode the final image and score against both payloads. |
| `cross_method` | TrustMark then VideoSeal, and VideoSeal then TrustMark. Decode both marks from each final image. |
| `copy_attack` | Mark donor i with TrustMark; estimate marked-minus-denoised using adaptive Wiener 5x5 or median 3x3 per channel. Transfer to unmarked target (i+1) mod n with strengths 1, 2, 3 and target local-standard-deviation weighting. Include unmarked target controls. |

The `fair` default selects the first 532 image filenames in sorted order from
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

## Fair scenario

`config.yaml` selects `fair`, with 532 sorted images: the first 32 calibrate
strength and are excluded from **both** evaluation quality points. The remaining
500 share the same per-image messages across methods' quality points. Legacy
scenarios still use their original loops and metrics; set their desired
`n_images` explicitly (previous default: 200). `run.sh` and its fixed
`python -u main.py --config config.yaml` entry remain unchanged.

This extended node sets `fair.quality_points: [psnr_matched]`, skipping the
default evaluation point. Omitting the option retains the original
`[default, psnr_matched]` behavior. The list must be nonempty, contain only these
names, and have no duplicates. Calibration still measures the default strength
and retains the same search and JSON calibration fields.

TrustMark Q/BCH_5 inserts 61 payload bits, 35 BCH bits and 4 version bits. We
form the 100-bit reference using upstream `ecc.encode_binary([payload])`, exactly
as `TrustMark.encode` does. A temporary forward hook on `model.decoder.decoder`
captures the logits during the **unchanged upstream `decode` call**, before its
zero threshold and ECC decoding. It is removed even on failure. This retains
upstream ROI selection, resize and normalization. In the inspected 0.9.2 source,
Q uses **245x245 for decoding**, while encoding uses 256x256; the wrapper does not
assume both sizes are 256. Native ECC results from that same call remain separate.
VideoSeal keeps the released `preds[1:] > 0` rule for all 256 raw bits.

Every attacked marked image contributes a full raw-word accuracy, including ECC
failures. Unexpected bit counts or nonfinite TrustMark logits stop the experiment
instead of silently dropping observations. Both methods use the exact upper tail
`P(X >= matching_bits | Bin(raw_length, 0.5))`, at alpha **1e-3 and 1e-6**.
Supplementary native ID recovery compares the entire native output with the
61/256-bit payload. It is labeled **ECC 유무가 달라 직접 비교 불가** in JSON.
Native detection is TrustMark's ECC flag; VideoSeal's value is null.

For each method and attack, unmarked originals are decoded against independent
**uniform random raw references**, including all 100 TrustMark bits (not BCH
codewords). This gives an empirical FPR for each alpha under the stated null.
The original is subjected to the same attack, including crop-only. Its decoded
control is reused across quality points because embedding strength cannot affect
an unmarked image; repeated controls are paired, not extra independent samples.
Equal alpha sets a common nominal bound under independent fair bit matches.
BCH/version correlations mean that this theoretical model alone does not prove
equal real false-positive rates for deployed structured IDs. The measured control
FPR must be read with its CI; 500 images cannot resolve an FPR of 1e-6.

`default` uses TrustMark `WM_STRENGTH=1.0` and the loaded VideoSeal blender's
default. `psnr_matched` uses one absolute strength scalar per method, chosen by
bounded bisection of the calibration **arithmetic mean of per-image PSNR in dB**,
targeting 42.0 +/- 0.3. VideoSeal's actual attribute is
`model.blender.scaling_w`; its pinned `models/wam.py` constructs the blender and
`models/blender.py` uses the scalar in blending. It is restored after each embed.
The search range (0.05 to 8.0) and 16-iteration budget are configurable under
`fair`. JSON records defaults, all trials, selected absolute strengths, achieved
calibration PSNR, reachability and tolerance status. If the target is outside the
range or tolerance is not reached, the closest sampled value is used and the
failure is explicit. No evaluation image participates in calibration. Evaluation
PSNR can differ from calibration PSNR and is reported separately in aggregates.

The 39 in-memory conditions are none; JPEG quality 90/70/50/30/20/10/5 (4:2:0);
Lanczos resize at 0.75/0.5/0.25/0.125/0.0625 and back to 512; center crop
retaining approximately 90/75/60/50/40/25/10% **area**, each with resize-back and
crop-only variants; Gaussian blur sigma 1/2/3/4/6/8 (Pillow radius convention);
rotation 2/5/10/15/30/45 degrees, bilinear, black fill,
`expand=False`. Crop-only images reach the native decoder at their cropped size.
No lossless PNG control enters this scenario. Aggregate `mean_psnr` always measures
the **pre-attack marked image against the original**, so crop geometry does not
change or invalidate the quality comparison. Infinite means use null with
`psnr_infinite_n`; infinite observations are never silently removed.

All proportion metrics, including empirical FPR and native ECC detection, include
Wilson 95% CIs. Raw accuracy reports the mean and an image-level percentile
bootstrap CI (1000 resamples, fixed seed). These are per-cell intervals without
multiple-comparison correction. Messages preserve NumPy
`SeedSequence([seed, sorted_image_index, stream])`; new payload streams 111/121
and independent control streams 112/122 avoid legacy streams. Decoder work is
batch size one. A progress line appears every 10 evaluated images. Existing
runtime allocator/workspace limits are retained.

For 500 evaluation images and two methods, the original fair grid required
60,000 decodes (20 attacks times two marked quality points plus one unmarked
control). This node requires 78,000 (39 attacks times one marked point plus one
control), or 1.30 times the decode work; evaluation embeds fall from 2,000 to
1,000. With unchanged calibration, budget roughly 1.2–1.3 times the original
fair runtime if decoding dominates. This is an estimate, without GPU timing.

Fair outputs are `outputs/results.json` (configuration, versions, calibration,
filenames, memory and quality/method/attack aggregates), `outputs/per_image.csv`
(one row per evaluated image/method/quality/attack, with control scores on the
same row), and `outputs/summary.md` (one table per quality point). Summary cells
are `verified@1e-3 % (Wilson CI) / raw bit accuracy`. The final log line remains
`RESULT_JSON ` plus compact aggregate JSON; per-image observations are not copied
into that JSON. A full default run yields 40,000 CSV rows and 80 aggregate cells.

Source inspection references:

- [TrustMark source declaring version 0.9.2](https://github.com/adobe/trustmark/blob/main/python/setup.py)
- [TrustMark decode/subimage_decode/encode](https://github.com/adobe/trustmark/blob/main/python/trustmark/trustmark.py)
- [TrustMark binary codeword construction](https://github.com/adobe/trustmark/blob/main/python/trustmark/datalayer.py)
- [Pinned VideoSeal blender and scaling_w](https://github.com/facebookresearch/videoseal/blob/870ca7fb33578b90f14c602016b6c2788096226e/videoseal/models/blender.py)
- [Pinned image embed path](https://github.com/facebookresearch/videoseal/blob/870ca7fb33578b90f14c602016b6c2788096226e/videoseal/models/wam.py)

Limitations: this is one dataset and one model/configuration per method, with
different payload lengths and ECC designs. Known-message verification requires
the reference and does not measure blind detection. TrustMark may not target
crop robustness by design. Google SynthID and Amazon have no public detector
available for this comparison and are not evaluated. Timing and GPU memory on the
RTX 5090 must be measured on the execution host; local CPU checks do not establish
GPU throughput or model robustness.

Local syntax check (no model packages required):

```bash
python3 -m py_compile main.py settings.py images.py attacks.py wm.py runtime.py metrics.py scenarios.py errors.py
bash -n run.sh
```

CPU-only statistical/attack/calibration/output checks (no watermark weights):

```bash
python -m pytest -q tests/test_fair.py
```

The APIs and release artifacts were checked against public sources. Full pip
resolution, checkpoint downloads, numerical model inference, and RTX 5090 memory
usage still require execution on the remote host; syntax checks do not verify
them. No commits are made by these scripts.
