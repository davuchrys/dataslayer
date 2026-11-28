# Human start annotations — handoff, 19 Nov 2026

These are the user's manual TRAINING annotations, not AI-generated visual labels.
182 subject/behaviour pairs (104 cheat, 78 normal), covering 364 front/side videos.
Writing_Answers videos need no start annotation. All 182 rows are saved, with zero unsure flags.

## Contents
- features/human_intervals.csv: original user marks. This is the primary source.
- features/train_clips.csv: 6456 original-grid one-second clips with applied human phase labels AND unchanged automatic visible labels.
- features/per_video_phase_starts.csv: 416 video identities and authoritative human_start_s / phase_start; Writing_Answers has no human start.
- features/train_meta.csv: maps video identity to relative training path.
- features/folds.csv: our subject folds. These differ from E26's original folds; do not silently mix them.
- features/train_clips_auto.csv: automatic-label backup used for the before/after comparison and exact rebuild.
- src/labels_from_human.py + src/common.py: original application logic and dependency. Inspect before adapting to another repository; --apply rewrites files in that repository's features directory and expects its train_intervals.csv.
- label_report.json and manifest.json: change counts and SHA-256 hashes.

## Meaning and timing
start_s is the onset of the named behaviour in the FRONT view, in seconds.
SIDE onset = start_s + lag_frames / 30. Positive lag means the side-view onset is later.
Use human_intervals.csv lag_frames for this calculation. The old automatic lag/onset fields in other historical interval files are not authoritative human marks.
Each pair is one performance filmed from two views. Training-only pairing is allowed; never use this to group test sequences.
visible is a camera-visibility flag (both/front/side), NOT a per-frame cheating label.
unsure records annotation uncertainty; zero means the user did not flag uncertainty, not a guarantee of perfect annotation.
bursts is EMPTY because the GUI collected starts only. The user did not mark action ends or individual repeated peeks.

## Applying labels to your clips
Match videos by subject + camera/angle + behaviour, not CSV row number.
For an original-grid clip at second k (frames 30*k through 30*k+29):
  after = clip(k + 1 - human_onset, 0, 1)
  active = after >= 0.5 (allow a tiny floating-point tolerance)
  phase = named behaviour if active, otherwise Writing
  cheat_phase = 1 only if active AND the video belongs to a cheating behaviour
  boundary = 1 when 0.2 <= after <= 0.8; exclude these clips from PHASE training loss
For Writing_Answers, phase is always Writing and cheat_phase is always zero.
For shifted clips, substitute the actual start_frame/30 for k. E26 uses stride 15; its half-second-shifted clips cannot be joined by clip ordinal to our stride-30 table.
On the original grid, use the supplied boundary column directly. Do not overwrite it with common.add_label_columns's legacy start-minus-one rule.

Primary target in our current experiments is cheat_phase. The binary cheating behaviours are Looking_Under_the_Desk, Reading_Hidden_Notes, Repeated_Peeking, Using_Smartwatch. Normal behaviours remain binary normal after their onset as well.
state, cheat_vis, coverage and vis_boundary are AUTOMATIC v3 labels, NOT human-verified visible-action labels. Human starts do not establish whether every subsequent second visibly shows cheating.

User's contextual guidance: repeated peeking is followed by writing; using a smartwatch involves the other hand interacting with the watch. These are annotation cues, not permission to inspect adjacent test sequences or new official competition rules. Only the user, not an AI viewing frames, supplies manual labels.

## Did these annotations improve the model?
No demonstrated performance gain yet. 145/6456 binary phase labels changed (2.25%), 249 phase-class labels changed (3.86%), and 499 boundary masks changed; visible labels did not change.
For whole-frame+crop DINO LR, the old model rescored on these SAME human labels gave phase F1 0.7790, versus 0.7774 after retraining on them. This small decline does not show an improvement. Some baseline optimizer fits hit their iteration cap.
The old-label score 0.7892 is not a valid before/after comparator because its evaluation truth differs.
E26's public 0.8212602 model uses video-level MIL training and did not use these annotations. Its original proxy 0.8104 versus human-label rescore 0.7858 reflects changed evaluation labels/boundary inclusion, not retraining or proof the annotations damaged the model.
A controlled comparison of original MIL vs human-phase supervision vs a combined loss on identical subject folds is still needed. Keep the best original E26 model unchanged during that comparison.

## Constraints
Training data only. No test data, raw videos/images, credentials or forbidden test-structure assets are included. Never fit on test or choose thresholds/weights from test predictions. Each test sequence is predicted independently. Do not submit automatically.
