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
| `fair_policy` (default) | Five calibrated methods, 250 images x 10 hops. Each hop a party with a seeded preferred method embeds under one of five policies (same, naive, cyclic, multiwm = detect via ID registry + inherit manifest chain + no same-method re-embedding + depth cap 3, detect_chain = detect + chain but overwrite allowed), clean and with JPEG q85 after every hop. Reports history recovery H_chain, mark survival H_wm, latest_all, PSNR and paired final-hop differences. | Options: `conditions` (clean, jpeg85, platform = resize 0.75 + JPEG q85), `distortion_conditions` (final minor-modification set, distortions.py), `c2pa` (real signed sidecar C2PA manifests per hop, chain recovery via soft bindings, c2pa_ledger.py). Current config: E5 C2PA end-to-end, 50 images, clean + platform.
| `fair_cross_repeat` | Three mixed-method schedules over 20 rounds; track first ID, latest ID and latest ID from the first technology. |
| `fair_repeat` | Same-method re-embedding for 20 rounds with fixed fair-matched strength; latest-message accuracy and cumulative quality curves. |
| `fair` | Common raw-bit verification at two alpha levels, default/matched quality, 20 attack conditions, independent unmarked controls and 95% confidence intervals. |
| `baseline` | Each method separately; none, JPEG80, JPEG50, 256px resize/back, center crop retaining approximately 50% area, lossless RGB PNG round trip. Both decoders also see every unmarked original. |
| `overwrite_same` | TrustMark P1 followed by a different P2. Decode the final image and score against both payloads. |
| `cross_method` | TrustMark then VideoSeal, and VideoSeal then TrustMark. Decode both marks from each final image. |
| `copy_attack` | Mark donor i with TrustMark; estimate marked-minus-denoised using adaptive Wiener 5x5 or median 3x3 per channel. Transfer to unmarked target (i+1) mod n with strengths 1, 2, 3 and target local-standard-deviation weighting. Include unmarked target controls. |

The `fair_cross_repeat` default selects the first 532 image filenames in sorted order from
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

The following metric conventions describe the legacy scenarios; the `fair`,
`fair_repeat` and `fair_cross_repeat` sections below define their complete-word scoring and failure handling.
Legacy metrics are detection rate, exact whole-message match rate, mean per-image bit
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

For `fair`, select `scenario: fair`, with 532 sorted images: the first 32 calibrate
strength and are excluded from **both** evaluation quality points. The remaining
500 share the same per-image messages across methods' quality points. Legacy
scenarios still use their original loops and metrics; set their desired
`n_images` explicitly (previous default: 200). `run.sh` and its fixed
`python -u main.py --config config.yaml` entry remain unchanged.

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

The 20 in-memory conditions are none; JPEG quality 90/70/50/30 (4:2:0); Lanczos
resize at 0.75/0.5/0.25 and back to 512; center crop retaining approximately
90/75/50/25% **area**, each with resize-back and crop-only variants; Gaussian blur
sigma 1/2 (Pillow radius convention); rotation 2/5 degrees, bilinear, black fill,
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

## fair_repeat: same-method re-watermarking (20 rounds)

Select `scenario: fair_repeat` in `config.yaml`. The execution contract remains
`bash run.sh` on the remote GPU host. Existing scenarios remain selectable.
The first 32 sorted images calibrate each base method's **solo, single-insertion**
mean PSNR to 42.0 ± 0.3 dB using the existing fair `CalibrationSet`; the remaining
500 images evaluate. Check `calibration[].target_achieved` and `status`: as in fair,
an unreachable target uses the closest sampled strength and is explicitly reported.
The same selected absolute strength is used for every subsequent insertion; there
is no recalibration on the increasingly distorted image.

TrustMark Q/BCH_5 (61 payload / 100 raw bits) and VideoSeal (256 bits) each start
from the original, independently. At round k=1..20, insert a new independent
message into the previous **uint8 RGB** result. Every insertion and removal crosses
an explicit clip/round uint8 boundary. Decode the current image once per round,
then compare that same decoded word against all k historical messages.
The only condition is `none` (no transformations), evaluated every round.
`fair_repeat.rounds` can be reduced for a smoke run.

The main figure follows the TrustMark *Re-watermarking Performance* layout:
watermark times on x; top panel mean insertion PSNR **vs the original**, bottom
panel latest-message bit accuracy. Both panels include image-bootstrap 95% CI.
This uses fair-matched strength and the configured ECC payload, so it is a format
comparison, not an exact reproduction of the paper's experimental settings.

- `latest_bit_acc`: TrustMark/RM use the ECC-decoded 61-bit native payload when
  detection succeeds and the returned payload has 61 bits. On ECC failure or an
  unexpected schema length, compare the actual **raw systematic first 61 bits**
  instead. No image receives a fabricated 0.5 score. `ecc_failure_n` and
  `payload_raw_fallback_n` disclose failures and all fallback uses separately.
  VideoSeal uses its full 256-bit output.
- `latest_raw_bit_acc`: TrustMark/RM's full 100-bit codeword accuracy; VideoSeal's
  256-bit accuracy. Both payload and raw accuracy with CI are in JSON/curve CSV.
- `latest_verified`, `first_verified`, `any_prior_verified`, `all_verified`, and
  `per_layer_verified[i-1]`: fair's full-raw-word exact binomial p≤1e-3 test.
  Any/all use paired image-level events, never products of marginal rates.
  `any_prior_verified` is null at k=1. Every cell carries a Wilson 95% CI.
- Latest/first raw accuracy and native exact ID recovery are supplementary.
  Native ID equality uses the unmodified native decoder output even on failure;
  payload fallback does not turn native recovery into a success.
- `mean_psnr_vs_original` and `mean_psnr_after_removal` contain mean/CI in dB.
  Infinity is represented as null with an explicit infinite count, never by
  dropping images. No removal measurement exists at k=1.

`fair_repeat.trustmark_rm: true` requests a third curve using the same Q encoder
and decoder plus Q's remover. The locally inspected pinned trustmark 0.9.2 source
includes `trustmark_rm_Q` model entries and `remove_watermark`. When the remover
loads, `trustmark_rm` removes the previous watermark before each k≥2 insertion
(removal strength 1.0), quantizes, and inserts using the same solo-calibrated
TrustMark strength. Round 1 embeds directly into the unmarked original. Its
insertion and removal PSNR are both measured vs the original. If upstream model
loading returns no remover, omit the RM method and record the reason in
`results.json` and the log. There is no switch to P. Runtime inference errors
abort rather than silently omitting failed images. Local fake-codec verification
does not establish real Q-remover runtime compatibility on the remote host.

Message RNG keys are `SeedSequence([seed, sorted_image_index, method_base+k])`,
with bases 2110/2210/2310 for TrustMark/VideoSeal/RM. Round 0 is reserved for an
independent uniform **raw** null reference, retaining fair's conditional binomial
FPR convention. Each unmarked original is decoded under none exactly once
per method for FPR; controls are not pooled across repeated rounds. Calibration
keeps fair's existing streams. Confidence intervals reuse fair's Wilson and
1000-resample image bootstrap (seed stream 901). Per-cell intervals have no
multiplicity correction. Verification is known-message testing, not blind presence
detection; correlated BCH/version bits retain fair's limitations.

Artifacts in `output_dir` (default `outputs/`):

- `results.json`: config, versions, calibration trials/strengths, filenames,
  all method×attack×k aggregates including the triangular per-layer matrix,
  original FPR, RM availability/reason, conventions, and memory statistics.
- `per_image.csv`: one image×method×attack×k×layer row with raw accuracy, p-value,
  verification, native recovery, PSNR, and latest payload/fallback information.
  Stage-level fields repeat across layer rows: select one layer per stage when
  recomputing stage metrics. Raw words/messages are omitted to bound size.
- `summary.md`: per-method/attack tables, k=1..20 for none, with latest/first/
  any-prior/all detection, PSNR, and latest payload/raw accuracy.
- `rewatermark_curve.csv`: mean/CI and fallback counts for every method/attack/k.
- `rewatermark.png`: two-panel, none-only figure rendered with matplotlib's Agg
  backend. `requirements.txt` includes matplotlib and the unchanged installer
  installs it. CSV is always written; if matplotlib is absent, the reason is
  recorded and the CSV remains available.

The last log line is `RESULT_JSON ` followed by compact strict JSON including
aggregates/per-layer matrices and metadata, excluding per-image observations.

CPU verification (without loading model weights or running a GPU):

```bash
python -m py_compile *.py tests/*.py
python -m pytest -q
```

The fake pixel codec exercises 3 evaluation images × 3 and 20 rounds, fair calibration,
chained quantized distortion, removal/reset, none-only evaluation, layer matrices,
paired aggregates, ECC/raw fallback, strict JSON, and artifact writing. It tests
control flow and statistics, not model robustness.

Expected work with none-only evaluation:

- Two methods: 20,000 embeddings, 20,000 marked decodes + 1,000 original decodes.
- With Q RM: **30,000 embeddings**, 30,000 marked decodes + 1,500 original decodes,
  plus 9,500 removals. Historical-message comparisons reuse each decoder output.
- Solo calibration adds at most 2×32×(3+16)=1,216 embeddings with current search
  settings.

No GPU timing has been measured locally. As a planning example, if each model
operation averages 0.1–0.5 s on the target GPU, the two-method case is roughly
1.2–6 hours and the RM case roughly 2–10 hours, before model downloads and CPU
scoring/CI/CSV overhead. These are throughput assumptions, not benchmark results;
use actual early-run timings to refine them. Shared-GPU contention can dominate.

## fair_cross_repeat: other-method re-watermarking (20 rounds)

The default `config.yaml` selects `fair_cross_repeat`; execute with the unchanged
`bash run.sh` on the remote GPU host. No local GPU run is needed for unit tests.
This scenario reuses fair's solo `CalibrationSet` on the first 32 sorted images
(42.0 ± 0.3 dB), then evaluates the remaining 500 images. Check calibration
`target_achieved` and `status`: unreachable targets use the closest sampled
strength, as in fair_repeat. Each technology keeps its solo strength at every
round; cumulative distortion is never recalibrated. The Q remover is not loaded.
`fair_cross_repeat.rounds` defaults to 20 and accepts 1..20 independently of
`fair_repeat.rounds` and `fair_repeat.trustmark_rm`.

Each condition starts independently from the same original:

| Condition | k=1 | k=2..20 |
| --- | --- | --- |
| `tm_then_vs` | TM with m1 | VS with a new message every round |
| `vs_then_tm` | VS with m1 | TM with a new message every round |
| `alternate_tm_vs` | TM with m1 | VS on even k; TM on odd k, each with a new message |

Every insertion crosses the same explicit clip/round uint8 RGB boundary as
fair_repeat. Only `none` is evaluated. At **every** round, both decoders read the
current image, once each, even at k=1. Each historical reference is tested using
its own technology's decoded word. Decoder copies never feed the next insertion.

Message keys are `SeedSequence([seed, sorted_image_index, condition_base+k])`:
3100/3200/3300 for the table's three conditions, respectively. These streams are
disjoint from fair, legacy and fair_repeat streams. Draws are independent across
condition/image/round; accidental identical payloads are not rejected. Calibration
retains fair's streams 111/121. FPR decodes each unmarked evaluation original once
per technology, using independent uniform **raw** references at streams 3400
(TM) and 3500 (VS). FPR is shared across conditions and is not pooled over rounds.

For each condition×k, JSON contains:

- `first_bit_acc`, `first_raw_bit_acc`, `first_verified`, and
  `first_native_id_recovery`, always referring to m1.
- `latest_bit_acc`, `latest_raw_bit_acc`, `latest_verified`, and native recovery,
  referring to insertion k, regardless of technology.
- `latest_A_bit_acc`, `latest_A_raw_bit_acc`, `latest_A_verified`, and native
  recovery, referring to the latest insertion using the **first** technology A.
  This is m1 in the two one-way schedules; in alternating rounds it advances on
  odd k and remains the preceding odd layer on even k.
- `per_layer_verified[i-1]` for insertion i, with `layer_methods` identifying each
  layer's technology. Rows k=1..20 form a triangular historical detection matrix.
- `mean_psnr_vs_original` with CI and `psnr_infinite_n`. Infinite mean is null
  with its count; no images are dropped.

All payload accuracy uses the existing `score_repeat` rule: TM's native ECC
61-bit output when detected with the expected length, otherwise actual raw
systematic bits 0..60. Full TM raw 100-bit accuracy is also reported. VS uses
256 bits. First/latest/latest_A have separate ECC-failure and raw-fallback counts.
Native ID recovery is exact unmodified native payload equality, independent of
fallback. Verification uses `match_score`'s full-raw exact binomial p≤1e-3 test.
Rates (including FPR) have Wilson 95% CI; accuracy and mean dB PSNR use fair's
1000-resample image bootstrap, stream 901. Per-cell intervals have no multiplicity
correction. This is known-message verification; TM's BCH/version correlations
and the distinction from blind presence detection remain as documented for fair.

Artifacts in `outputs/`:

- `results.json`: config/provenance, calibration trials, strengths, filename split,
  schedules/seeds, all aggregates, original TM/VS FPR, conventions and memory.
  The final log line is `RESULT_JSON ` followed by the same compact JSON object.
- `summary.md`: one table per condition; rows k=1..20, columns first ID payload
  accuracy, first ID verification, latest payload accuracy, latest verification,
  and PSNR, each with CI.
- `cross_rewatermark.png`: the same 8×7-inch shared-x two-panel style as
  fair_repeat, with **Bit Accuracy above PSNR** as specified for this experiment
  (fair_repeat itself keeps its original PSNR-above-accuracy order). Each
  condition has a bold first-ID line and a thin dashed latest-ID line in a shared
  color; PSNR has one line per condition. English labels, x=1..20, 95% CI shading.
- `cross_curve.csv`: means/CIs for payload/raw first/latest/latest_A and PSNR,
  selected rates/CIs, layer technology identifiers and infinite counts.
- `per_image.csv`: one image×condition×round×historical-layer row, including
  payload/raw accuracy, p-value, native recovery, fallback and PSNR. Stage PSNR
  repeats across layers; select one layer per stage for quality averaging.

The default evaluation makes **30,000 insertions** (15,000 per technology) and
**60,000 round decodes** (30,000 per technology), plus 1,000 original FPR decodes
and solo calibration (up to 1,216 insertions for both methods at 16 iterations).
For per-call seconds E_TM/E_VS/D_TM/D_VS, model time is approximately
`15000*(E_TM+E_VS) + 30500*(D_TM+D_VS)`, plus calibration, image I/O and CPU
statistics/output time. Using the same 100–500 ms per-operation planning range
as fair_repeat gives about **2.5–12.6 hours** before calibration and CPU overhead.
This is an assumption-based estimate, not a measured GPU benchmark; actual
remote GPU/model timings determine duration.

## fair_five_cycle

`config.yaml` now selects `fair_five_cycle`; the `bash run.sh` entry point is
unchanged. No GPU run was performed during implementation. Existing scenario
implementations and their calibration/scoring rules are unchanged.

- First 32 sorted images calibrate five independent, fixed solo strengths to
  PSNR 42.0 +/-0.3 dB using `CalibrationSet`. Any load error, malformed raw word,
  or unsuccessful calibration aborts with the method name and closest trial;
  methods are never skipped. The new adapters all support scalable residuals.
- A uses the next `fair_five_cycle.cycle_images: 60` images, 12 per rotation.
  The schedule is TrustMark, VideoSeal, HiDDeN, MBRS, DWT-DCT-SVD, rotated by
  evaluation ordinal modulo five, repeated four times (20 insertions).
  The image count must be divisible by five. All five detectors read each
  quantized round; every historical ID is scored with its own detector.
- B uses the next `pair_images: 100` images after the calibration prefix (so A
  and B overlap). Each image supplies all 20 ordered off-diagonal pairs.
  Five solo A images are reused across overwriters and cross-FPR controls;
  only one original's five solo images are retained at a time. B also records
  solo A verification and erasure conditional on solo A verifying, distinguishing
  failed initial embedding from interference. The matrix diagonal is untested
  (`null`/N/A), not a measured zero.
- C summarizes original and cross-method false verification rates. Decoder
  reads are collected while B's solo images are in memory, avoiding image files
  or a second embedding pass. Null references are independent uniform **raw**
  words, shared across image-source controls for each image/detector. These are
  paired controls, not independent replicates or blind detector thresholds.
- `n_images` must cover calibration + max(cycle_images, pair_images); default
  132. Extra selected images are unused. Both evaluation prefixes exclude all
  calibration images. Every round explicitly clips/rounds to RGB uint8.

Adapters:

| Method | Native/raw bits | Resolution and strength |
| --- | --- | --- |
| TrustMark | 61/100 | Existing Q/BCH_5 adapter; absolute WM_STRENGTH |
| VideoSeal | 256/256 | Existing default adapter and checkpoint path; absolute blender.scaling_w |
| HiDDeN | 48/48 | `videoseal.models.baselines.build_baseline('hidden')`, 256 processing size, default scaling_w 0.2 |
| MBRS | 256/256 | `build_baseline('mbrs')`, 256 processing size, default scaling_w 1.0 |
| DWT-DCT-SVD | 48/48 | `invisible-watermark==0.2.0`, OpenCV BGR at 512; original + strength * (encoded - original) |

The baseline adapters use VideoSeal's image-mode `embed`/`detect` pipeline:
resize to 256 with bilinear antialiasing, compute the baseline watermark
residual, upsample it to 512 and add it to the original. Detection resizes to
256; the adapter uses upstream normalization and zero-logit bit thresholds.
Strength is the absolute residual multiplier in the upstream blender (not a
second resize of the entire watermarked image). Upstream HiDDeN already emits
a residual, whereas upstream MBRS subtracts the low-resolution input internally.

`huggingface_hub` downloads only the required baseline files from
[`tangtianzhong/img-wm-torchscript`](https://huggingface.co/tangtianzhong/img-wm-torchscript/tree/845dc751783db2a03a4b14ea600b0a4a9aba89aa),
pinned to `845dc751783db2a03a4b14ea600b0a4a9aba89aa`, into `ckpts/`:
`hidden_{encoder,decoder}_48b.pt`, `mbrs_256_m256_{encoder,decoder}.pt`.
The MBRS loader also ensures the hidden encoder exists because the pinned
upstream builder asserts its presence unconditionally. These filenames do not
replace VideoSeal's checkpoint. See the pinned
[baseline implementation](https://github.com/facebookresearch/videoseal/blob/870ca7fb33578b90f14c602016b6c2788096226e/videoseal/models/baselines.py)
and [image pipeline](https://github.com/facebookresearch/videoseal/blob/870ca7fb33578b90f14c602016b6c2788096226e/videoseal/models/wam.py).

A writes `outputs/cycle_results.json` and logs `RESULT_JSON_CYCLE ` **before** B
or plotting starts; B failure preserves this checkpoint. Final artifacts are
`results.json`, `summary.md`, `five_cycle.png`, `pair_matrix.png`, followed by
one final `RESULT_JSON ` log line. Figures use English labels; cycle curves
include image-bootstrap 95% bands. Round JSON reports latest IDs and first-cycle
IDs by technology, both pooled and per rotation. Missing latest IDs are omitted
before insertion, and `all5_latest_verified` is null before round five; afterwards
it is one joint event per image. PSNR infinity is represented by null plus an
explicit infinite count. Native exact recovery and TrustMark payload fallback
follow `fair_repeat`; raw accuracy is reported separately.

`message_survival` retains rotation, insertion round, current round, method,
other-method overwrite count and same-method overwrite count. Each cell has
one observation per image and Wilson/bootstrap intervals. `age_survival` pools
by method and both overwrite counts, averages correlated IDs within each image,
then bootstraps those image means. It reports both observation and image counts;
repeated IDs are never treated as independent binomial trials. All intervals
are per-cell, with no multiple-testing correction. Known-message binomial tests
use each method's full raw length and p <= 1e-3. TrustMark's correlated BCH bits
retain the interpretation limitations of the existing fair protocol.

Planning estimates (not measured GPU performance): calibration 5–20 minutes,
A 20–60 minutes, B including control decoding 10–45 minutes, C summary under one
minute. Downloads are extra. Start logs report these ranges; every processed
image reports elapsed time and extrapolated remaining time. A requires 1,200
embeds and 6,000 decodes at defaults; B requires 2,500 embeds and 7,000 decodes
including reused controls. CPU DWT/SVD work and GPU speed can change these
ranges; the one-hour A target must be checked on the remote GPU.

Implementation validation (CPU only, PyTorch 2.6.0 / VideoSeal 1.0 at the pinned
commit; remote requirements remain CUDA PyTorch 2.11): `py_compile` passed and
39 pytest tests passed, including fake-codec cycle/pair/control integration,
failed-calibration abort, and preservation of A when B raises. Mutation checks
confirmed tests reject a broken rotation, `any` replacing the image-level
all5 conjunction, reused message streams, and solo scores replacing post-B
scores. Both figures were rendered and visually inspected.

Actual pinned HiDDeN/MBRS weights downloaded successfully. Each new adapter
embedded/decoded a 512x512 `skimage.data.astronaut()` image on CPU. The extra
one-image `CalibrationSet` smoke reached the target with these fixed strengths
(calibration message differs from the subsequently tested message):

| Adapter | Strength | Calibration PSNR | Test PSNR | Test raw accuracy | p-value |
| --- | --- | --- | --- | --- | --- |
| HiDDeN | 0.055681 | 41.871 | 41.424 | 41/48 (85.42%) | 3.12e-7 |
| MBRS | 1.625797 | 42.281 | 42.061 | 256/256 (100%) | 8.64e-78 |
| DWT-DCT-SVD | 0.594676 | 41.985 | 41.944 | 48/48 (100%) | 3.55e-15 |

All three tested messages verified; HiDDeN did not exactly recover its native
ID at matched strength. This smoke verifies adapter execution and calibration,
not 60/100-image experiment performance or evaluation-wide PSNR tolerance.
The five-method config allows strengths down to 0.001 so baseline residuals
can be attenuated sufficiently; existing `FairSettings` defaults stay intact.
