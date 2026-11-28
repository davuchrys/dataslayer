# E26 handoff: pose + body geometry + RTMW + Gaze-LLE, MIL f0.3

Prepared 19 Nov 2026 for comparing and blending with a teammate's VideoMAE model.

## 1. Identity check (verified)

| Item | Value |
|---|---|
| Experiment tag | `e13_mil_feat_pose+feat_body+feat_rtmw+feat_gaze_f0.3_b1.0` (E26 in the team log) |
| Submission file | `test/e26_mil_pose-body-rtmw-gaze_thr0.5_LB0.8213.csv` |
| Public LB | **0.8212602** |
| Positives in submission | 281 / 1515 |
| Threshold | 0.5, fixed in advance. Not tuned on OOF or test. |

Checks performed:

- `label = (prob_ensemble_original >= 0.5)` reproduces the submitted CSV exactly (0 differing rows).
- Rows are in the same order as `sample_submission.csv`.
- Retraining with `code/train_e26.py`, which is the same code plus weight saving, reproduces the original OOF and test probabilities. The largest difference is 3e-8 for OOF and 1.4e-7 for test, and 0 labels change.
- No mismatch was found.

## 2. Validation scores (out-of-fold, phase proxy)

Training labels are **video-level only** (see section 4), so there are no frame-level ground-truth labels for evaluation. We evaluate on a heuristic "phase proxy":

- `proxy_label_phase = 1` iff the clip comes from a cheat video **and** starts at or after 7.5 s. Every other clip is 0.
- `proxy_eval_mask = 1` keeps only non-overlapping clips (`start_frame % 30 == 0`). It drops cheat-video clips that start in the ambiguous window between 6.5 s and 7.5 s.
- This rule is a team heuristic, not organiser ground truth.

| Predictions | Macro-F1 @0.5 | AUC | F1 fold 0–4 |
|---|---|---|---|
| Ensemble (3 seeds × 5 folds) | **0.8104** | 0.8624 | .833 .832 .765 .795 .821 |
| Seed 42 only | 0.8068 | 0.8602 | .840 .823 .767 .790 .806 |
| Seed 7 only | 0.8054 | 0.8589 | .811 .825 .772 .794 .821 |
| Seed 2024 only | 0.8032 | 0.8564 | .819 .821 .756 .792 .825 |

Clip AUC against the plain **video** label (non-overlapping clips) is 0.683. It is low by construction, because the early "still normal" part of a cheat video counts as positive.

The same 0.8104 is in `oof/validation_scores.json`.

**Selection bias.** E26 was picked among many variants by this proxy and by public LB. In 10-seed reruns the same configuration averages 0.804, so 0.8104 is partly seed luck. Proxy differences below about 0.007 behaved like noise.

## 3. Pipeline

Train videos (1280×720 .MOV) are resized to **640×360 JPG, quality 95**, which matches the test frames. One clip is 30 frames (1 s), with clip starts every 15 frames.

### Per-frame extraction

Extraction runs on frames 0, 2, 4, … (stride 2). Odd frames are filled by **linear interpolation within the same video or sequence**.

1. **YOLO11s-pose** (`ultralytics`; `classes=[0]`, `conf=0.25`, `half=True`, `imgsz=640`). Takes the highest-confidence person: 17 keypoints and a box.
   - A missing person is filled from the nearest frame of the same group.
2. **RTMW-x wholebody, 133 keypoints** (ONNX, input 288×384), top-down using the YOLO person box.
3. **Gaze-LLE** `gazelle_dinov2_vitb14_inout`.
   - Input: the whole frame resized to 448×448 with ImageNet normalisation, plus a head box built from RTMW face keypoints (padding 0.35).
   - Output: a 64×64 heatmap (argmax gives the gaze point; 4×4 average pooling gives a 16×16 map) and an in/out score.

### Features per frame

97 dimensions in total, concatenated in this order. Names are in `metadata/feature_names.json`.

| Block | Dims | Content |
|---|---|---|
| `feat_pose` | 49 | 13 upper-body keypoints relative to mid-shoulder ÷ max(shoulder width, 0.15·box height); 13 confidences; yaw/pitch/eye-yaw, wrist distances, wrist heights, elbow cosines. Clipped to ±10. |
| `feat_body` | 14 | Body line from mid-hip to mid-shoulder: lean sin/cos, head offset perpendicular and along the line, shoulder tilt, line length ÷ box height, hip confidences, log1p(50·speed) of nose, shoulders, wrists and their mean (speed computed within the group). |
| `feat_rtmw` | 23 | Face yaw ×2, pitch, roll, face size, face score; per hand: position relative to nose and shoulder, spread, score; hand distance; log1p(10·|Δ|) speed of head yaw/pitch and both hand centres. |
| `feat_gaze` | 11 | Gaze vector relative to the head box (tanh dx/dy, sin/cos angle, log distance), gaze y, in/out, heatmap max and entropy, speed of dx/dy. |
| boxes | 4 | Person box ÷ (640, 360). Used by the model's box branch. |

There are **no fitted scalers or transforms**. Normalisation is the model's own `LayerNorm`. No train or test statistic is computed anywhere.

### Model

`SeqNet(kind='conv')` from `code/src/seq_utils.py`:

- Input: LayerNorm → Dropout 0.3 → Linear(97→128) → GELU.
- Box branch: box plus box minus clip-mean box plus centre (10 values) → Linear 16.
- Temporal part: Conv1d(144→128, k5) → GELU → Dropout → Conv1d(128→128, k5) → GELU.
- Pooling: mean and max over the 30 frames.
- Two heads: binary (2) and 8 behaviours.

**Clip probability** = 0.5·sigmoid(binary logit₁ − logit₀) + 0.5·Σ softmax(behaviour head)[behaviours 4–7, the cheat behaviours].

## 4. Training (MIL, `code/train_e26.py`)

**Bag and labels**
- Each bag is a training video. Its label is the video label: cheat if the behaviour is one of Looking_Under_the_Desk, Reading_Hidden_Notes, Repeated_Peeking or Using_Smartwatch.
- The behaviour index (0–7) is used as an auxiliary label.
- No manual or time-based labels are used in training.

**Batch**
- 32 videos per step. From each video, K=8 clips are taken with stratified random starts spread over the whole video.

**Loss**
- Normal video: binary cross-entropy (BCE) pushes all 8 clips to normal, plus behaviour cross-entropy (label smoothing 0.1).
- Cheat video: BCE on the mean of the top-r (r = round(8·0.3) = 2) clip logits, pushed to cheat, plus behaviour cross-entropy on those top-r clips.
- Behaviour loss weight: 1.0.

**Optimiser**
- AdamW, learning rate 1e-3, weight decay 1e-2, OneCycle schedule (pct_start 0.1).
- 20 epochs × 60 steps.

**Cross-validation and seeds**
- 5 folds grouped by **subject** (`metadata/subject_folds.csv`; 26 subjects, assigned by a seeded permutation, seed 42).
- Seeds 42, 7 and 2024. Fold f with seed s uses `torch.manual_seed(s+f)` and `np.random.default_rng(s+f)`.
- That gives 15 models.

**Aggregation**
- OOF: the mean over the 3 seeds of the held-out fold model.
- Test: the mean over all 15 models.
- Final label: prob ≥ 0.5.

**Boundary handling**
- Training never uses clip timing: MIL picks the top clips itself.
- Timing matters only for the evaluation proxy in section 2.

## 5. Files

```
README.md
metadata/
  subject_folds.csv        subject -> fold
  videos.csv               video_id, subject, camera, behavior(_idx), label, fold, n_frame, fps,
                           train_row_start / train_row_end_excl   <- rows in every train feature array
  clips.csv                clip_id, video_id, subject, camera, behavior, fold, start_frame, start_sec, n_frames=30,
                           duration_sec=1, train_row_start (rows start..start+29), train_label_video,
                           proxy_label_phase, proxy_eval_mask
  test_row_mapping.csv     sample_submission id -> row of test arrays (same order as sample_submission)
  feature_names.json
oof/
  e26_oof.csv              per clip: fold, prob_seed42/7/2024, prob_ensemble_rerun, prob_ensemble_original, is_out_of_fold
  validation_scores.json
test/
  e26_test_probs.csv       id, prob_ensemble_original (the submitted one), prob_seed{s}_fold{f} (15 models, rerun),
                           prob_ensemble_rerun, label_thr0.5
  e26_mil_pose-body-rtmw-gaze_thr0.5_LB0.8213.csv   exact submitted CSV
weights/
  e26_seed{42,7,2024}_fold{0..4}.pt   SeqNet state_dicts (in_dim 97, conv, hid 128, drop 0.3, use_box)
  config.json
pretrained/
  yolo11s-pose.pt                     sha256 1060bda4a27012060eca246f9b2adeea22eabb045a1e58f8d229be29b7ebc2ba
  gazelle_dinov2_vitb14_inout.pt      sha256 451f76e5a1fa14429283d8612785d9aa94362f4754cb8a27d650482e3a2ac00e
code/
  src/utils.py, pose_utils.py, seq_utils.py   shared code (project root via env DS_ROOT)
  prepare_frames_and_folds.py   step 0: frames, folds, clips
  extract_yolo_pose.py          step 1: YOLO pose raw
  extract_rtmw_gaze.py          step 2: RTMW + Gaze-LLE raw   (args: train|test)
  build_pose_feat.py            step 3a
  build_body_feat.py            step 3b (arg A)
  build_rtmw_gaze_feat.py       step 3c (arg all)
  train_e26.py                  step 4: training + OOF + weights
  e26_features.py               per-group feature functions (used by predict_one.py)
  predict_one.py                independent single-sequence inference
  requirements_freeze.txt
```

Every OOF value comes from a model that never saw that subject. `train_e26.py` asserts there is no subject overlap between the training videos and the held-out clips. **There are no in-sample predictions in this package.**

The OOF file has every clip at stride 15, so neighbouring clips overlap. Use `proxy_eval_mask` for the non-overlapping evaluation set.

### Pretrained models not included (too large; verify by SHA256)

- **RTMW-x ONNX**: `rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122`. This is the rtmlib/OpenMMLab ONNX SDK build, file `end2end.onnx`, sha256 `bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054`.
- **DINOv2 ViT-B/14 backbone** for Gaze-LLE, loaded through `torch.hub` (`facebookresearch/dinov2`), file `dinov2_vitb14_pretrain.pth`, sha256 `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`.
- **Gaze-LLE code**: github.com/fkryan/gazelle at commit `2d78f9f3bd2a5db360354954ec1a4c526ee8ab55`. Point `GAZELLE_REPO` at the clone.

### Environment

Python 3.12, torch 2.14.1+cu126, ultralytics 8.4.215, onnxruntime-gpu 1.22.0, rtmlib, numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, opencv 5.0.0. Full list: `code/requirements_freeze.txt`. Tested on an RTX 4050 6 GB.

## 6. Commands

```bash
export DS_ROOT=/path/to/project          # contains data/train, data/test, processed/, models/
export GAZELLE_REPO=/path/to/gazelle MODELS_DIR_PRETRAINED=/path/to/pretrained   # pretrained/ also needs rtmw_x/end2end.onnx
cd code
python prepare_frames_and_folds.py
python extract_yolo_pose.py train test
python extract_rtmw_gaze.py train && python extract_rtmw_gaze.py test
python build_pose_feat.py && python build_body_feat.py A && python build_rtmw_gaze_feat.py all
python train_e26.py ../e26_out                  # ~3 min on RTX 4050; NO_TEST=1 to skip batch test prediction
python predict_one.py ../weights /path/to/data/test/test_seq_00001     # one independent sequence -> id,prob,label
```

To train from the cached features, put the arrays from `e26_train_features.zip` at `$DS_ROOT/processed/feat_{pose,body,rtmw,gaze}/train.npy` and `feat_pose/train_boxes.npy`, with `videos.csv` and `clips.csv` in `processed/`. Then run `NO_TEST=1 python train_e26.py out`.

Feature row mapping: video `v` occupies rows `train_row_start … train_row_end_excl-1` of every train array. Frame `t` of `v` is row `train_row_start + t`.

## 7. Independence of test predictions

- Each test sequence is a 30×D tensor built only from its own 30 frames.
- Speeds, missing-box fills and interpolation stay inside the sequence.
- `box_features` uses the mean over the clip's own 30 frames.
- No normalisation statistics. The threshold was fixed at 0.5 before any test prediction.
- No test-structure linking, grouping, pseudo-labels or test-distribution statistics were used for E26.
- `predict_one.py` builds everything from scratch for every call.

**Verification on 20 random test sequences** (predict_one vs. the cached batch features that produced the submission):

- Mean absolute feature difference 0.0003–0.007; largest absolute probability difference 0.021; **0/20 labels changed**.
- The differences come from YOLO and Gaze-LLE fp16 numerics with a different batch composition. The original extraction batched frames from several sequences (64 frames for YOLO, 32 for RTMW/Gaze). Each image is still processed independently, and no state is shared.
- 35 of 1515 test probabilities lie between 0.45 and 0.55, and 8 lie between 0.48 and 0.52. Those few could flip under fully per-sequence re-extraction.

## 8. Known limitations and missing items

- **Box fallback in the original raw extraction** (RTMW/Gaze step and the RTMW feature build) carried the last valid box across group boundaries. In practice it never fired: on the sampled frames, **0 of 100,080 train frames and 0 of 22,725 test frames** had a missing person box. The handoff code fills within each group only, and its outputs are identical. Recomputing train features with the handoff functions gives max difference 0.0 on the checked videos.
- **Not bit-deterministic.** cuDNN is not forced deterministic. Reruns match to about 1e-7.
- **OOF per seed and the 15 test vectors per model** come from the verified rerun. The original run saved only ensemble averages, which are included as `prob_ensemble_original`. The per-fold weights of the original run were not saved, so the weights here are from the rerun, whose probabilities match the original to 1e-7.
- **Evaluation labels** (`proxy_label_phase`) are a heuristic. Accurate per-second labels need manual annotation, which a teammate is doing (no AI assistance, FAQ #42).
- **Pretrained models:**
  - Gaze-LLE's head was trained by its authors on GazeFollow. YOLO is COCO-pretrained. RTMW was trained on the Cocktail14 datasets.
  - Pretrained weights are allowed for feature extraction under the FAQ. A clarification question to the organisers about Gaze-LLE is pending.
- **Raw RTMW/Gaze arrays** (`processed/rtmw_gaze_{train,test}_raw.npz`, ~160 MB) are not included. The derived train features are in `e26_train_features.zip`.
- **Test features** are not included, as the request asked for training features only. Test probabilities are included.
- **Raw videos and frames are not included** (they contain faces).
- `_not_allowed_test_structure/` was not accessed or included.
