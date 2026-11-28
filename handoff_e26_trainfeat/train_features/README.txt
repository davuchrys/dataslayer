E26 cached TRAINING features (float16), rows = all frames of all 416 train videos in videos.csv order (199,957 rows).
Video v occupies rows train_row_start .. train_row_end_excl-1 (see ../videos.csv); frame t of v = row train_row_start + t.
Clip c = rows clips.train_row_start .. +29. Concat order for the model: feat_pose(49) | feat_body(14) | feat_rtmw(23) | feat_gaze(11) = 97.
boxes_train.npy = person box /(640,360), float32, used by the model's box branch. Names: ../feature_names.json.
Frames 0,2,4.. are model outputs; odd frames are linear interpolation within the same video. No scaling/normalisation fitted.
