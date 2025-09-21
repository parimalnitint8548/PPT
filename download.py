"""
video_level_split_and_save.py

Creates a video-level train/val split and saves sampled frames to disk.
Targets: 25k fake + 25k real images total (20k/5k per class train/val with 80/20 split).

Requirements:
  pip install datasets pillow tqdm

Usage:
  python video_level_split_and_save.py
"""

import os
import math
import random
from collections import defaultdict
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

# ------- CONFIG -------
HF_DATASET = "xingjunm/WildDeepfake"   # Hugging Face dataset id
SPLIT_NAME = "train"                   # dataset split provided by HF (often 'train')
OUT_ROOT = "wilddeepfake_splits"       # output root folder
TARGET_PER_CLASS = 25000               # total images per class (fake and real)
TRAIN_RATIO = 0.8                      # train/val split by video
FRAMES_PER_VIDEO_DEFAULT = 20           # fallback frames per video if needed
SEED = 42
MAX_PER_VIDEO = None                   # optional cap of frames saved from any single video
# ----------------------

random.seed(SEED)

# helper - create output dirs
train_fake_dir = os.path.join(OUT_ROOT, "train", "fake")
train_real_dir = os.path.join(OUT_ROOT, "train", "real")
val_fake_dir   = os.path.join(OUT_ROOT, "val",   "fake")
val_real_dir   = os.path.join(OUT_ROOT, "val",   "real")
for d in (train_fake_dir, train_real_dir, val_fake_dir, val_real_dir):
    os.makedirs(d, exist_ok=True)

print("Loading dataset (this may download/cache if not available locally)...")
ds = load_dataset(HF_DATASET, split=SPLIT_NAME)  # map-style

print("Dataset features:", ds.features)

# ------- helper functions -------
def get_video_id(example, idx):
    """
    Try to extract a stable video id from common fields.
    Adjust if your dataset uses different keys.
    """
    # common keys tried in order
    for k in ("video_id", "video", "file", "path", "video_path"):
        if k in example and example[k] is not None:
            val = example[k]
            if isinstance(val, str):
                return os.path.splitext(os.path.basename(val))[0]
            if isinstance(val, dict) and "path" in val:
                return os.path.splitext(os.path.basename(val["path"]))[0]
    # fallback to index-based id (not ideal but safe)
    return f"idx_{idx}"

def ensure_pil(img_like):
    # HF image features are often PIL.Image already.
    if isinstance(img_like, Image.Image):
        return img_like
    try:
        return Image.fromarray(img_like)
    except Exception:
        # If it's a dict with 'bytes' or 'path'
        if isinstance(img_like, dict):
            if "path" in img_like:
                return Image.open(img_like["path"]).convert("RGB")
            if "bytes" in img_like:
                from io import BytesIO
                return Image.open(BytesIO(img_like["bytes"])).convert("RGB")
        raise

# Build video_id -> list of example indices
print("Grouping dataset by video id...")
video_map = defaultdict(list)  # video_id -> list of (index, example)
for i, ex in enumerate(tqdm(ds, desc="Iterating dataset")):
    vid = get_video_id(ex, i)
    video_map[vid].append((i, ex))

# Collect video lists separated by class (assuming label 1=fake, 0=real)
# Inspect a single example if you're unsure about labels.
# If your dataset uses different label values, change the checks below.
example0 = ds[0]
print("Example sample keys:", list(example0.keys()))
print("Example sample snippet (for debugging):")
for k in ("label", "labels", "video", "video_id", "image", "path"):
    if k in example0:
        print(" ", k, "->", type(example0[k]), example0.get(k))

fake_videos = []
real_videos = []
unknown_videos = []

for vid, exlist in video_map.items():
    # determine video's label via majority label of frames in that video (robust)
    labels = [ex[1].get("label", ex[1].get("labels")) for ex in exlist]
    # normalize None
    labels = [int(l) if l is not None else None for l in labels]
    # majority vote
    labels_nonnull = [l for l in labels if l is not None]
    if len(labels_nonnull) == 0:
        unknown_videos.append(vid)
        continue
    maj = max(set(labels_nonnull), key=labels_nonnull.count)
    if maj == 1:
        fake_videos.append(vid)
    elif maj == 0:
        real_videos.append(vid)
    else:
        # if labels are something else, you may need to map them; treat as unknown
        unknown_videos.append(vid)

print(f"Found {len(fake_videos)} fake videos, {len(real_videos)} real videos, {len(unknown_videos)} unknown.")

if len(fake_videos) == 0 or len(real_videos) == 0:
    raise RuntimeError("No fake or real videos found — inspect ds.features and label values and update mapping logic.")

# Decide frames_per_video to meet TARGET_PER_CLASS given available videos
def compute_frames_per_video(num_videos, target_images, fallback=FRAMES_PER_VIDEO_DEFAULT):
    per_vid = math.ceil(target_images / num_videos)
    return max(1, per_vid)

frames_per_video_fake = compute_frames_per_video(len(fake_videos), TARGET_PER_CLASS)
frames_per_video_real = compute_frames_per_video(len(real_videos), TARGET_PER_CLASS)
frames_per_video = max(1, min(frames_per_video_fake, frames_per_video_real))
print(f"Frames per video chosen = {frames_per_video} (fake per-video need {frames_per_video_fake}, real need {frames_per_video_real})")

# If frames_per_video is too high, warn user
if frames_per_video > 50:
    print("WARNING: frames_per_video is large (>50). Consider using more videos or fewer target images per class.")

# Sample videos to use (if there are more videos than needed)
def choose_videos(vid_list, target_images, frames_per_video):
    vids_needed = math.ceil(target_images / frames_per_video)
    vids_needed = min(vids_needed, len(vid_list))
    sampled = random.sample(vid_list, vids_needed)
    return sampled

chosen_fake_vids = choose_videos(fake_videos, TARGET_PER_CLASS, frames_per_video)
chosen_real_vids = choose_videos(real_videos, TARGET_PER_CLASS, frames_per_video)
print(f"Chosen {len(chosen_fake_vids)} fake videos, {len(chosen_real_vids)} real videos.")

# Now split chosen videos into train/val by video
def split_vids(vids, train_ratio=TRAIN_RATIO):
    random.shuffle(vids)
    ntrain = int(len(vids) * train_ratio)
    return vids[:ntrain], vids[ntrain:]

fake_train_vids, fake_val_vids = split_vids(chosen_fake_vids)
real_train_vids, real_val_vids = split_vids(chosen_real_vids)
print(f"fake -> train {len(fake_train_vids)} val {len(fake_val_vids)}; real -> train {len(real_train_vids)} val {len(real_val_vids)}")

# Helper: select N frames evenly from the available frames of a video
def select_frames_for_video(exlist, num_frames):
    """
    exlist: list of (index, example) for that video
    returns: list of examples (chosen) sampled evenly across exlist
    """
    total = len(exlist)
    if total <= num_frames:
        # take all (or as many as available)
        chosen = [ex for (i, ex) in exlist]
        return chosen
    # pick positions evenly spaced
    indices = [round(i * (total - 1) / (num_frames - 1)) for i in range(num_frames)]
    chosen = [exlist[i][1] for i in indices]
    return chosen

# Save function that writes examples (images) to disk, keeping count target per class
def save_examples_for_vids(vids, out_dir, class_label, frames_per_vid, target_total):
    saved = 0
    os.makedirs(out_dir, exist_ok=True)
    for vid in tqdm(vids, desc=f"Saving {class_label} vids to {out_dir}"):
        exlist = video_map[vid]
        chosen_examples = select_frames_for_video(exlist, frames_per_vid)
        for ex in chosen_examples:
            if saved >= target_total:
                return saved
            try:
                img = ex.get("image", ex.get("frame", ex.get("img")))
                pil = ensure_pil(img)
            except Exception as e:
                # try fallback: if example has 'path' key
                try:
                    if "path" in ex:
                        pil = Image.open(ex["path"]).convert("RGB")
                    else:
                        # skip if we can't decode
                        continue
                except Exception:
                    continue
            # create filename
            fname = f"{class_label}_{saved:06d}.jpg"
            pil.save(os.path.join(out_dir, fname), format="JPEG", quality=95)
            saved += 1
    return saved

# Save train fake
target_train_fake = int(TARGET_PER_CLASS * TRAIN_RATIO)
target_val_fake   = TARGET_PER_CLASS - target_train_fake
target_train_real = int(TARGET_PER_CLASS * TRAIN_RATIO)
target_val_real   = TARGET_PER_CLASS - target_train_real

print("Target counts:")
print(" train fake:", target_train_fake, " val fake:", target_val_fake)
print(" train real:", target_train_real, " val real:", target_val_real)

# Save in order: train then val
saved_train_fake = save_examples_for_vids(fake_train_vids, train_fake_dir, "fake", frames_per_video, target_train_fake)
print("Saved train fake:", saved_train_fake)
if saved_train_fake < target_train_fake:
    # attempt to fill from the validation vids as well (unlikely but safe)
    print("Not enough frames saved for train fake; attempting to use val fake vids to fill remainder.")
    needed = target_train_fake - saved_train_fake
    saved_more = save_examples_for_vids(fake_val_vids, train_fake_dir, "fake", frames_per_video, needed)
    saved_train_fake += saved_more
    print("After fill, train fake:", saved_train_fake)

saved_train_real = save_examples_for_vids(real_train_vids, train_real_dir, "real", frames_per_video, target_train_real)
print("Saved train real:", saved_train_real)
if saved_train_real < target_train_real:
    print("Not enough frames saved for train real; attempting to use val real vids to fill remainder.")
    needed = target_train_real - saved_train_real
    saved_more = save_examples_for_vids(real_val_vids, train_real_dir, "real", frames_per_video, needed)
    saved_train_real += saved_more
    print("After fill, train real:", saved_train_real)

# Save val sets (note: some frames might already have been used to fill train; we still attempt)
saved_val_fake = save_examples_for_vids(fake_val_vids, val_fake_dir, "fake", frames_per_video, target_val_fake)
print("Saved val fake:", saved_val_fake)
saved_val_real = save_examples_for_vids(real_val_vids, val_real_dir, "real", frames_per_video, target_val_real)
print("Saved val real:", saved_val_real)

print("Final counts:")
print(" train/fake:", len(os.listdir(train_fake_dir)))
print(" train/real:", len(os.listdir(train_real_dir)))
print(" val/fake:", len(os.listdir(val_fake_dir)))
print(" val/real:", len(os.listdir(val_real_dir)))

print("Done. Files saved to:", OUT_ROOT)
