"""Convert four raw SO101 tasks using OpenPI's pinned LeRobot API.

Raw files are read-only. Images and absolute actions are preserved.
Writes two disjoint, local multi-task datasets under HF_LEROBOT_HOME.
"""
import argparse
from collections import Counter
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

TASK_DIRS = (
    "block_to_plate1210_dualcam20_v1",
    "close_drawer1209_dualcam20_v1",
    "cup_to_bowl1208_dualcam20_v1",
    "cup_to_drawer1210_dualcam20_v1",
)
MAP = {
    "image": "observation.images.image",
    "wrist_image": "observation.images.image2",
    "state": "observation.state",
    "actions": "action",
}
AXES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FEATURES = {
    key: {"dtype": "image", "shape": (480, 640, 3), "names": ["height", "width", "channel"]}
    for key in ("observation.images.image", "observation.images.image2")
}
FEATURES.update({
    key: {"dtype": "float32", "shape": (6,), "names": AXES}
    for key in ("observation.state", "action")
})
COLUMNS = [*MAP, "task_index"]


def plan(source, seed, smoke):
    splits = {"train": [], "val": []}
    for name in TASK_DIRS:
        folder = source / name
        info = json.loads((folder / "meta/info.json").read_text())
        if info["fps"] != 20:
            raise ValueError(f"{name}: expected 20 FPS, got {info['fps']}")
        for raw, target in MAP.items():
            feature = info["features"][raw]
            expected = FEATURES[target]
            if tuple(feature["shape"]) != expected["shape"] or feature["dtype"] != expected["dtype"]:
                raise ValueError(f"{name}: unexpected feature {raw}: {feature}")
        tasks = {
            entry["task_index"]: entry["task"]
            for line in (folder / "meta/tasks.jsonl").read_text().splitlines()
            if line.strip()
            for entry in [json.loads(line)]
        }
        if len(tasks) != 1 or not all(isinstance(t, str) and t.strip() for t in tasks.values()):
            raise ValueError(f"{name}: expected exactly one nonempty instruction")
        files = sorted((folder / "data").glob("chunk-*/episode_*.parquet"))
        if len(files) != 50 or info.get("total_episodes") != len(files):
            raise ValueError(f"{name}: expected 50 complete episodes, found {len(files)}")
        ids = [int(p.stem.removeprefix("episode_")) for p in files]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name}: duplicate episode IDs")
        episodes = []
        for ep, path in zip(ids, files):
            with pq.ParquetFile(path) as parquet:
                rows = parquet.metadata.num_rows
                if rows <= 0 or set(COLUMNS) - set(parquet.schema_arrow.names):
                    raise ValueError(f"{path}: empty episode or missing columns")
            episodes.append((name, ep, path, rows, tasks))
        if sum(x[3] for x in episodes) != info["total_frames"]:
            raise ValueError(f"{name}: parquet frame count disagrees with metadata")
        val_ids = set(random.Random(seed).sample(ids, 10))
        for split in splits:
            selected = [x for x in episodes if (x[1] in val_ids) == (split == "val")]
            splits[split].extend(selected[:1] if smoke else selected)
    return splits


def convert_frame(row, tasks):
    frame = {"task": tasks[row["task_index"]]}
    for raw, target in MAP.items():
        spec = FEATURES[target]
        if spec["dtype"] == "image":
            payload = row[raw]
            with Image.open(BytesIO(payload["bytes"])) as im:
                value = np.array(im.convert("RGB"), dtype=np.uint8)
        else:
            value = np.asarray(row[raw], dtype=np.float32)
            if not np.isfinite(value).all():
                raise ValueError(f"Nonfinite {raw}")
        if value.shape != spec["shape"]:
            raise ValueError(f"{raw}: expected {spec['shape']}, got {value.shape}")
        frame[target] = value
    return frame


def export(repo_id, root, episodes):
    dataset = LeRobotDataset.create(
        repo_id=repo_id, root=root, fps=20, robot_type="so101_follower",
        features=deepcopy(FEATURES), use_videos=False,
        image_writer_processes=0, image_writer_threads=0,
    )
    manifest = []
    offset = 0
    for i, (name, ep, path, expected, tasks) in enumerate(episodes):
        count = 0
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=16, columns=COLUMNS):
                for row in batch.to_pylist():
                    dataset.add_frame(convert_frame(row, tasks))
                    count += 1
        if count != expected:
            raise RuntimeError(f"{path}: read {count} frames, expected {expected}")
        dataset.save_episode()
        manifest.append({
            "episode_index": i, "source_task": name, "source_episode": ep,
            "source_path": str(path), "frames": count, "first_index": offset,
            "prompt": next(iter(tasks.values())),
        })
        offset += count
        print(f"{repo_id}: [{i+1}/{len(episodes)}] {name}/{path.name}: {count} frames", flush=True)
    del dataset
    reloaded = LeRobotDataset(repo_id=repo_id, root=root)
    if reloaded.num_episodes != len(episodes) or reloaded.num_frames != offset:
        raise RuntimeError(f"{repo_id}: mismatch in reloaded counts")
    for row in manifest:
        sample = reloaded[row["first_index"]]
        if tuple(sample["action"].shape) != (6,) or tuple(sample["observation.state"].shape) != (6,):
            raise RuntimeError(f"{repo_id}: bad state/action shape")
        if sample["task"] != row["prompt"]:
            raise RuntimeError(f"{repo_id}: incorrect task label")
        for key in ("observation.images.image", "observation.images.image2"):
            if tuple(sample[key].shape) != (3, 480, 640):
                raise RuntimeError(f"{repo_id}: bad camera shape for {key}: {sample[key].shape}")
    del reloaded
    print(f"Verified {repo_id}: {len(episodes)} episodes, {offset} frames", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("/data/Xixixi/Dataset/SO101"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--smoke", action="store_true", help="Only one episode per task per split")
    args = parser.parse_args()
    source = args.source.resolve()
    home = Path(HF_LEROBOT_HOME).resolve()
    prefix = "so101_multitask_v1" + ("_smoke" if args.smoke else "")
    repo_ids = {split: f"local/{prefix}_{split}" for split in ("train", "val")}
    targets = {split: home / repo for split, repo in repo_ids.items()}
    manifest_path = home / "local" / f"{prefix}_split_manifest.json"
    for path in [*targets.values(), manifest_path]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        if path.is_relative_to(source):
            raise ValueError("Output must be outside the source dataset")
    splits = plan(source, args.seed, args.smoke)
    for split, episodes in splits.items():
        print(f"{split}: {dict(Counter(x[0] for x in episodes))}, "
              f"{sum(x[3] for x in episodes)} frames")
    print(f"Destination: {home}", flush=True)
    home.mkdir(parents=True, exist_ok=True)
    (home / "local").mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".so101-convert-", dir=home) as tmp:
        stage = Path(tmp)
        manifest = {"source": str(source), "seed": args.seed, "fps": 20,
                    "repo_ids": repo_ids, "smoke": args.smoke,
                    "action_representation": "recorded_absolute", "splits": {}}
        for split, repo_id in repo_ids.items():
            manifest["splits"][split] = export(repo_id, stage / split, splits[split])
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for split, target in targets.items():
            if target.exists():
                raise FileExistsError(target)
            (stage / split).rename(target)
        (stage / "manifest.json").rename(manifest_path)
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
