"""
resume_memory_safe.py

Memory-efficient resume script:
- builds mapping video_id -> list of example indices (ints) only
- fetches example data from dataset by index when saving
- safe to run from terminal; avoids keeping image objects in memory
"""

import os, math, random, json, time
from collections import defaultdict
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
import gc

# CONFIG - match previous run
HF_DATASET = "xingjunm/WildDeepfake"
SPLIT_NAME = "train"
OUT_ROOT = "wilddeepfake_splits"
TARGET_PER_CLASS = 25000
TRAIN_RATIO = 0.8
SEED = 42

random.seed(SEED)
os.makedirs(OUT_ROOT, exist_ok=True)

train_fake_dir = os.path.join(OUT_ROOT, "train", "fake")
train_real_dir = os.path.join(OUT_ROOT, "train", "real")
val_fake_dir   = os.path.join(OUT_ROOT, "val", "fake")
val_real_dir   = os.path.join(OUT_ROOT, "val", "real")
for d in (train_fake_dir, train_real_dir, val_fake_dir, val_real_dir):
    os.makedirs(d, exist_ok=True)

MANIFEST_PATH = os.path.join(OUT_ROOT, "manifest.json")
if os.path.exists(MANIFEST_PATH):
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)
else:
    manifest = {"saved_counts": {"train_fake":0,"train_real":0,"val_fake":0,"val_real":0},
                "video_indices_used": {} }

def save_manifest():
    tmp = MANIFEST_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, MANIFEST_PATH)

def current_counts():
    def count_dir(p):
        if not os.path.exists(p): return 0
        return len([f for f in os.listdir(p) if f.lower().endswith((".jpg",".jpeg",".png"))])
    return {
        "train_fake": count_dir(train_fake_dir),
        "train_real": count_dir(train_real_dir),
        "val_fake": count_dir(val_fake_dir),
        "val_real": count_dir(val_real_dir),
    }

print("Loading dataset (should use cache, no re-download if present)...")
ds = load_dataset(HF_DATASET, split=SPLIT_NAME)   # map-style
print("Dataset loaded. length =", len(ds))

def get_video_id(example, idx):
    for k in ("video_id","video","file","path","video_path"):
        if k in example and example[k] is not None:
            val = example[k]
            if isinstance(val, str):
                return os.path.splitext(os.path.basename(val))[0]
            if isinstance(val, dict) and "path" in val:
                return os.path.splitext(os.path.basename(val["path"]))[0]
    return f"idx_{idx}"

# Build video->indices mapping WITHOUT storing big objects
print("Building video -> indices mapping (memory-efficient)...")
video_map = defaultdict(list)
for i, ex in enumerate(tqdm(ds, desc="Scanning dataset")):
    vid = get_video_id(ex, i)
    video_map[vid].append(i)
# free a little memory
gc.collect()

# Categorize videos by majority label (we check labels by reading one example index per video)
fake_videos = []
real_videos = []
for vid, idxs in video_map.items():
    # examine first index to decide label
    try:
        ex = ds[idxs[0]]
    except Exception:
        continue
    label = ex.get("label", ex.get("labels"))
    if label is None:
        continue
    try:
        lab = int(label)
    except:
        continue
    if lab == 1:
        fake_videos.append(vid)
    elif lab == 0:
        real_videos.append(vid)

print(f"Found {len(fake_videos)} fake videos, {len(real_videos)} real videos.")

def compute_frames_per_video(num_videos, target_images, fallback=5):
    per_vid = math.ceil(target_images / num_videos)
    return max(1, per_vid)

frames_per_video = max(1, min(
    compute_frames_per_video(len(fake_videos), TARGET_PER_CLASS),
    compute_frames_per_video(len(real_videos), TARGET_PER_CLASS)
))
print("Frames per video chosen:", frames_per_video)

def choose_videos(vid_list, target_images, frames_per_video):
    vids_needed = math.ceil(target_images / frames_per_video)
    vids_needed = min(vids_needed, len(vid_list))
    return random.sample(vid_list, vids_needed)

chosen_fake_vids = choose_videos(fake_videos, TARGET_PER_CLASS, frames_per_video)
chosen_real_vids = choose_videos(real_videos, TARGET_PER_CLASS, frames_per_video)

def split_vids(vids, train_ratio=TRAIN_RATIO):
    random.shuffle(vids)
    ntrain = int(len(vids) * train_ratio)
    return vids[:ntrain], vids[ntrain:]

fake_train_vids, fake_val_vids = split_vids(chosen_fake_vids)
real_train_vids, real_val_vids = split_vids(chosen_real_vids)

print("Splits: fake train", len(fake_train_vids), "val", len(fake_val_vids))
print("      real train", len(real_train_vids), "val", len(real_val_vids))

# select frames evenly for a video (indices list -> example indices chosen)
def select_indices_for_video(idxs, num_frames):
    total = len(idxs)
    if total <= num_frames:
        return idxs[:]   # copy
    positions = [round(i * (total - 1) / (num_frames - 1)) for i in range(num_frames)]
    return [idxs[p] for p in positions]

def ensure_pil_from_example(example):
    img_like = example.get("image", example.get("frame", example.get("img")))
    if isinstance(img_like, Image.Image): return img_like
    if isinstance(img_like, dict):
        if "path" in img_like:
            return Image.open(img_like["path"]).convert("RGB")
        if "bytes" in img_like:
            from io import BytesIO
            return Image.open(BytesIO(img_like["bytes"])).convert("RGB")
    # if it's numpy array
    try:
        import numpy as np
        if isinstance(img_like, np.ndarray):
            return Image.fromarray(img_like)
    except Exception:
        pass
    # fallback: try loading by index path if present
    raise ValueError("Cannot convert example image to PIL")

def save_from_indices(indices, out_dir, prefix, target_total, manifest_key):
    saved = current_counts()[manifest_key]
    os.makedirs(out_dir, exist_ok=True)
    for idx in tqdm(indices, desc=f"Saving to {out_dir}"):
        if saved >= target_total:
            break
        try:
            ex = ds[idx]            # load only this example
            pil = ensure_pil_from_example(ex)
        except Exception:
            continue
        fname = f"{prefix}_{saved:06d}.jpg"
        fpath = os.path.join(out_dir, fname)
        if os.path.exists(fpath):
            saved += 1
            continue
        try:
            pil.save(fpath, format="JPEG", quality=95)
        except Exception:
            continue
        saved += 1
        manifest["saved_counts"][manifest_key] = saved
        # we can record which video index saved (optional)
    save_manifest()
    # free memory
    gc.collect()
    return saved

# Build sequence of indices to save for each split (but do NOT keep example objects)
def indices_for_vid_list(vids, frames_per_vid):
    all_indices = []
    for vid in vids:
        idxs = video_map[vid]
        chosen = select_indices_for_video(idxs, frames_per_vid)
        all_indices.extend(chosen)
    return all_indices

target_train_fake = int(TARGET_PER_CLASS * TRAIN_RATIO)
target_val_fake   = TARGET_PER_CLASS - target_train_fake
target_train_real = int(TARGET_PER_CLASS * TRAIN_RATIO)
target_val_real   = TARGET_PER_CLASS - target_train_real

print("Targets (train/val) per class:", target_train_fake, target_val_fake)

# Save in order: train fake, train real, val fake, val real
tf_indices = indices_for_vid_list(fake_train_vids, frames_per_video)
saved_tf = save_from_indices(tf_indices, train_fake_dir, "fake", target_train_fake, "train_fake")
print("Saved train fake:", saved_tf)

tr_indices = indices_for_vid_list(real_train_vids, frames_per_video)
saved_tr = save_from_indices(tr_indices, train_real_dir, "real", target_train_real, "train_real")
print("Saved train real:", saved_tr)

vf_indices = indices_for_vid_list(fake_val_vids, frames_per_video)
saved_vf = save_from_indices(vf_indices, val_fake_dir, "fake", target_val_fake, "val_fake")
print("Saved val fake:", saved_vf)

vr_indices = indices_for_vid_list(real_val_vids, frames_per_video)
saved_vr = save_from_indices(vr_indices, val_real_dir, "real", target_val_real, "val_real")
print("Saved val real:", saved_vr)

print("Done. Final counts:", current_counts())
