import cv2
import csv
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

DATA_DIR        = "./data"
OUTPUT_CSV      = "./landmark_data.csv"
HAND_MODEL_PATH = "hand_landmarker.task"

base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
options      = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2,               
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
)
detector  = vision.HandLandmarker.create_from_options(options)
valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

fieldnames = (
    ["label"]
    + [f"h0_{ax}{i}" for i in range(21) for ax in ["x","y","z"]]
    + [f"h1_{ax}{i}" for i in range(21) for ax in ["x","y","z"]]
)
EMPTY_HAND = {f"h{h}_{ax}{i}": 0.0
              for h in range(2)
              for i in range(21)
              for ax in ["x","y","z"]}

already_done = set()
file_is_new  = not os.path.exists(OUTPUT_CSV) or os.path.getsize(OUTPUT_CSV) == 0

if not file_is_new:
    with open(OUTPUT_CSV, "r") as f:
        for row in csv.DictReader(f):
            already_done.add(row["label"])
    if already_done:
        print(f"📋 Already in CSV: {sorted(already_done)}")
        print(f"   These will be SKIPPED\n")

csv_file = open(OUTPUT_CSV, "a", newline="")
writer   = csv.DictWriter(csv_file, fieldnames=fieldnames)
if file_is_new:
    writer.writeheader()
label_folders = [f for f in sorted(os.listdir(DATA_DIR))
                 if os.path.isdir(os.path.join(DATA_DIR, f))]

print(f"Found folders: {label_folders}\n")

total_saved  = 0
total_failed = 0

for label in label_folders:

    if label in already_done:
        print(f"  ⏭  '{label}' already in CSV — skipping")
        continue

    folder_path = os.path.join(DATA_DIR, label)
    image_files = [f for f in os.listdir(folder_path)
                   if os.path.splitext(f)[1].lower() in valid_ext]

    if not image_files:
        print(f"  ⚠️  '{label}' folder empty — skipping")
        continue

    print(f"\n  Processing '{label}' — {len(image_files)} images")
    saved = failed = 0

    for fname in sorted(image_files):
        image = cv2.imread(os.path.join(folder_path, fname))
        if image is None:
            failed += 1
            continue

        rgb      = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = detector.detect(mp_image)

        if not result.hand_landmarks:
            failed += 1
            continue

        row = {"label": label, **EMPTY_HAND}

        for h_idx, hand in enumerate(result.hand_landmarks[:2]):
            for i, lm in enumerate(hand):
                row[f"h{h_idx}_x{i}"] = round(lm.x, 6)
                row[f"h{h_idx}_y{i}"] = round(lm.y, 6)
                row[f"h{h_idx}_z{i}"] = round(lm.z, 6)

        writer.writerow(row)
        csv_file.flush()
        saved += 1

    total_saved  += saved
    total_failed += failed
    print(f"   '{label}': {saved} saved  |   {failed} no hand detected")

csv_file.close()
detector.close()

print(f"\n{'─'*50}")
print(f"  Newly added : {total_saved} rows")
print(f"  Failed      : {total_failed}")
print(f"  CSV         : {OUTPUT_CSV}")
print(f"{'─'*50}\n  Final breakdown:")

counts = {}
with open(OUTPUT_CSV, "r") as f:
    for row in csv.DictReader(f):
        counts[row["label"]] = counts.get(row["label"], 0) + 1

for lbl, cnt in sorted(counts.items()):
    flag = "  LOW" if cnt < 100 else ""
    print(f"    {lbl:>15s}: {cnt:>4d} rows  {flag}")

print(f"\n Done ")