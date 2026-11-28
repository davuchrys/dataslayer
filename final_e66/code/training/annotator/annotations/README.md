# Manual annotations

`cheat_intervals.json` is written by `uv run python -m tools.annotator`.

Annotation of when the cheating action starts and ends inside **train** videos is
explicitly allowed (FAQ 14.2, 31, 48). FAQ 50.1 / 51 / 57 supersede the stricter FAQ 45: a
model may propose intervals as long as a human validates every label and no test data is
involved. A VLM may never be used anywhere (FAQ 26.3). Each entry maps a clip id to
half-open frame intervals:

```json
{ "01_side_Reading_Hidden_Notes": { "fps": 29.97, "n_frames": 488, "intervals": [[178, 300]] } }
```

`tools/features/build.py` turns intervals into per-window labels with a >= 50% overlap
rule, which implements "the sequence is labelled by the dominant behaviour in its 30
frames" (FAQ 44.3). Neutral stretches of a cheat video become **normal** windows
(FAQ 36.2 / 44.1), which is the whole reason this file exists.

## Annotation conventions

Agreed while annotating `subject_01`, apply them to every clip:

* **Start** = first frame where the cheat is unambiguous from the image alone: the motion
  onset of the action (e.g. the hand leaving its normal table position), not a preceding
  glance, stretch or unrelated fiddling.
* **End** = first frame where normal work visibly resumes: pen on paper, gaze on their own
  paper, body back in the working position. The physical return does **not** have to be
  visible - if the hand never reappears from under the desk, end where writing resumes.
* **Label what is visible, not what you infer.** A note hidden in the lap while the
  subject writes normally is not part of the label (FAQ 36.2 / 44.1).
* **One interval per episode.** Two peeks with normal writing between them are two
  intervals; never bridge neutral behaviour.
* **Borderline -> mark less, not more.** Under-marking loses a few positives; over-marking
  teaches the model that normal behaviour is cheating.
* **Hard negatives stay unmarked**: glancing at a watch without touching it, looking around
  while thinking, ordinary paper handling, hand dropping while still reading their paper.
* Boundaries only need to be right to about half a second: the label rule uses >= 50%
  overlap of a 30-frame window, so single frames do not change the outcome.

### Peeking in detail

A peek has four phases: prep shift (neutral) -> offset ramp -> hold/inspect -> return.

* **Start** at the onset of the goal-directed offset: the frame where the head/torso visibly
  leaves the normal working position *towards* the other desk. Not the prep shift before it
  (straightening up, shifting for comfort) - unless the movement already points at the target.
* **End** when normal work resumes: gaze back on their own paper, body back in position.
* **One interval per peek, never bridged.** Bridging only matters when the gap is real: with
  0.5 s between peeks the >= 50% rule labels the same windows either way, but a 2 s return to
  writing under a bridged interval turns 5 normal windows into cheats.
  Rule of thumb: if you can see them go back to writing, that is a gap; if you cannot, it is
  one event.

## Ordering while annotating

The annotator walks the 208 cheat clips in one of two orders (combo in the bottom row,
or `--group`):

* `subject` (default) - finish one subject's eight clips, then the next subject.
* `behaviour` - sweep every subject for one action+angle before moving on, which keeps
  the boundary definition fresh instead of switching behaviour every clip.

Next to the order combo, **jump to** lists the groups of the active ordering, so you can
start (or return) anywhere: subjects when ordering by subject, the four behaviours when
ordering by behaviour. Switching order keeps you on the same clip. Progress is saved after every mark, so
quitting and restarting resumes exactly where you left off (`return` jumps to the next
unannotated clip); only an unclosed `[` mark is lost.

## Rules ratified after the first pass (FAQ 63–73)

These supersede anything above that contradicts them:

* **Reading_Hidden_Notes**: the cheat label starts when the participant **uses or reads** the
  note, not when they merely take it out of a pocket (FAQ 64). Putting it away again can still be
  cheat if it is part of the dominant activity (FAQ 72.3). Holding the note while mostly writing
  their own answers is **normal** (FAQ 72.1).
* **Using_Smartwatch**: operating the watch is cheat even if the gaze stays on their own paper;
  merely looking at the screen is normal (FAQ 72.2). Start at the operation, not the raise.
* **Repeated_Peeking**: repeated, *directed* glances toward a note or another participant's paper;
  looking in various directions is `Looking_Around` (FAQ 69, 73.4). A single short glance is not
  automatically cheat - the dominant behaviour decides.
* **Start/end motion counts** as cheat when it already leads toward the cheating action (FAQ 63.2).
* **Front annotations may be reused for the side clip** of the same recording, time-shifted
  (FAQ 50.2) - annotate the front view and derive the side view instead of doing both.
* Model-assisted annotation is now allowed **if a human validates every label** and no test data is
  involved (FAQ 50.1, 51, 57).
