"""
Train and run real-time Tunisian Sign Language detection with
SSD MobileNet V2 FPNLite 320x320 (TensorFlow 2 Object Detection API).

What this script does:
1) Reads a folder-structured dataset and builds class labels.
2) Splits data into train / validation subsets.
3) Creates TF Object Detection API files (label map + TFRecords).
4) Downloads SSD MobileNet V2 FPNLite 320x320 pretrained checkpoint.
5) Fine-tunes the detector.
6) Exports a SavedModel.
7) Runs real-time webcam inference with OpenCV.

Important note about this dataset:
- The provided Tunisian Sign dataset is class-folder based (image classification style),
  not bounding-box annotated object detection style.
- To make it trainable for object detection as a baseline, this script uses one
  full-image bounding box [0, 0, 1, 1] for each image.
- This works as a practical starting point, but for best real-world detection,
  replace with true per-image bounding boxes.

Dependencies:
- TensorFlow 2.x
- OpenCV (opencv-python)
- requests
- TensorFlow Models Object Detection API installed in Python env

Example setup (one-time, may vary by OS/Python):
    pip install tensorflow opencv-python requests
    pip install tf-models-official

Usage:
    python train_tsl_ssd_realtime.py \
      --dataset_root Data \
      --output_dir outputs \
      --epochs 10 \
      --batch_size 8

Then run webcam inference only:
    python train_tsl_ssd_realtime.py \
      --mode webcam \
      --output_dir outputs
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import requests
import tensorflow as tf


# ------------------------------
# Reproducibility / constants
# ------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_NAME = "ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8"
MODEL_URL = (
    "http://download.tensorflow.org/models/object_detection/tf2/20200711/"
    f"{MODEL_NAME}.tar.gz"
)
INPUT_SIZE = (320, 320)


@dataclass
class Sample:
    image_path: str
    class_id: int
    class_name: str


def list_image_files(folder: Path) -> List[Path]:
    files: List[Path] = []
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            files.append(path)
    return sorted(files)


def discover_samples(dataset_root: Path) -> Tuple[List[Sample], Dict[int, str]]:
    """
    Build samples from folder hierarchy.

    Expected structure (example):
        Data/Category/SignClass/image.jpg

    We map each SignClass folder (path relative to dataset_root) to a class id.
    Using full relative class path avoids collisions if two categories share a name.
    """
    class_folders: List[Path] = []

    for category_dir in sorted([p for p in dataset_root.iterdir() if p.is_dir()]):
        for class_dir in sorted([p for p in category_dir.iterdir() if p.is_dir()]):
            if any(f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS for f in class_dir.iterdir()):
                class_folders.append(class_dir)

    if not class_folders:
        raise ValueError(
            f"No class folders with images found under: {dataset_root}. "
            "Check --dataset_root path."
        )

    class_to_id: Dict[str, int] = {}
    id_to_class: Dict[int, str] = {}
    samples: List[Sample] = []

    for class_dir in class_folders:
        relative_name = str(class_dir.relative_to(dataset_root)).replace("\\", "/")
        class_id = len(class_to_id) + 1  # Object Detection API label ids start at 1
        class_to_id[relative_name] = class_id
        id_to_class[class_id] = relative_name

        for image_path in list_image_files(class_dir):
            samples.append(
                Sample(
                    image_path=str(image_path),
                    class_id=class_id,
                    class_name=relative_name,
                )
            )

    if not samples:
        raise ValueError("No images were found in dataset folders.")

    return samples, id_to_class


def train_val_split(samples: Sequence[Sample], val_ratio: float = 0.2) -> Tuple[List[Sample], List[Sample]]:
    """Stratified split by class id."""
    by_class: Dict[int, List[Sample]] = {}
    for sample in samples:
        by_class.setdefault(sample.class_id, []).append(sample)

    train_samples: List[Sample] = []
    val_samples: List[Sample] = []

    for class_id, class_samples in by_class.items():
        class_samples = class_samples.copy()
        random.shuffle(class_samples)

        n_val = max(1, int(len(class_samples) * val_ratio)) if len(class_samples) > 1 else 0
        val_part = class_samples[:n_val]
        train_part = class_samples[n_val:]

        if not train_part and val_part:
            train_part, val_part = val_part, []

        train_samples.extend(train_part)
        val_samples.extend(val_part)

    random.shuffle(train_samples)
    random.shuffle(val_samples)
    print(f"Split done: train={len(train_samples)} | val={len(val_samples)}")
    return train_samples, val_samples


def write_label_map(id_to_class: Dict[int, str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for class_id, class_name in sorted(id_to_class.items()):
            f.write("item {\n")
            f.write(f"  id: {class_id}\n")
            f.write(f"  name: '{class_name}'\n")
            f.write("}\n\n")


def _bytes_feature(value: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _float_list_feature(values: List[float]) -> tf.train.Feature:
    return tf.train.Feature(float_list=tf.train.FloatList(value=values))


def _int64_feature(value: int) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def _int64_list_feature(values: List[int]) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=values))


def _bytes_list_feature(values: List[bytes]) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=values))


def create_tf_example(sample: Sample) -> tf.train.Example:
    """
    Build one detection example.

    Since this dataset has no bounding-box annotations, we use a full-image box.
    xmin, ymin, xmax, ymax are normalized in [0, 1].
    """
    image_path = Path(sample.image_path)
    encoded = image_path.read_bytes()

    decoded = tf.image.decode_image(encoded, channels=3)
    h = int(decoded.shape[0])
    w = int(decoded.shape[1])

    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image shape for {image_path}")

    filename = image_path.name.encode("utf-8")
    image_format = image_path.suffix.lower().replace(".", "").encode("utf-8")

    xmin = [0.0]
    ymin = [0.0]
    xmax = [1.0]
    ymax = [1.0]

    classes_text = [sample.class_name.encode("utf-8")]
    classes = [sample.class_id]

    feature = {
        "image/height": _int64_feature(h),
        "image/width": _int64_feature(w),
        "image/filename": _bytes_feature(filename),
        "image/source_id": _bytes_feature(filename),
        "image/encoded": _bytes_feature(encoded),
        "image/format": _bytes_feature(image_format),
        "image/object/bbox/xmin": _float_list_feature(xmin),
        "image/object/bbox/xmax": _float_list_feature(xmax),
        "image/object/bbox/ymin": _float_list_feature(ymin),
        "image/object/bbox/ymax": _float_list_feature(ymax),
        "image/object/class/text": _bytes_list_feature(classes_text),
        "image/object/class/label": _int64_list_feature(classes),
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))


def write_tfrecord(samples: Sequence[Sample], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tf.io.TFRecordWriter(str(output_path)) as writer:
        for idx, sample in enumerate(samples, start=1):
            try:
                example = create_tf_example(sample)
                writer.write(example.SerializeToString())
            except Exception as exc:
                print(f"[WARN] Skipping {sample.image_path}: {exc}")
            if idx % 500 == 0:
                print(f"  TFRecord progress: {idx}/{len(samples)}")


def download_pretrained_model(model_url: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / f"{MODEL_NAME}.tar.gz"
    extract_dir = output_dir / MODEL_NAME

    if extract_dir.exists() and (extract_dir / "pipeline.config").exists():
        print(f"Using existing pretrained model at: {extract_dir}")
        return extract_dir

    print(f"Downloading pretrained model from:\n  {model_url}")
    response = requests.get(model_url, stream=True, timeout=120)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    downloaded = 0
    with archive_path.open("wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = 100.0 * downloaded / total
                    print(f"  Download: {pct:5.1f}%", end="\r")

    print("\nExtracting pretrained model...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=output_dir)

    if not extract_dir.exists():
        raise FileNotFoundError(f"Extracted model folder not found: {extract_dir}")
    return extract_dir


def build_augmentation_model() -> tf.keras.Sequential:
    """Image augmentations used during training."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(mode="horizontal"),
            tf.keras.layers.RandomRotation(factor=0.08),
            tf.keras.layers.RandomZoom(height_factor=(-0.1, 0.1), width_factor=(-0.1, 0.1)),
        ],
        name="augmentation",
    )


def parse_for_training(sample: Sample) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Parse one sample into (image, class_id).
    """
    image_bytes = tf.io.read_file(sample.image_path)
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, INPUT_SIZE)
    class_id = tf.convert_to_tensor(sample.class_id, dtype=tf.int32)
    return image, class_id


def make_tf_dataset(
    samples: Sequence[Sample],
    batch_size: int,
    augment: bool,
    augmenter: tf.keras.Sequential | None,
) -> tf.data.Dataset:
    image_paths = [sample.image_path for sample in samples]
    class_ids = [sample.class_id for sample in samples]

    ds = tf.data.Dataset.from_tensor_slices((image_paths, class_ids))

    def _load(image_path: tf.Tensor, class_id: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        image_bytes = tf.io.read_file(image_path)
        image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
        image = tf.image.convert_image_dtype(image, tf.float32)
        image = tf.image.resize(image, INPUT_SIZE)
        return image, class_id

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)

    if augment and augmenter is not None:
        ds = ds.map(
            lambda image, class_id: (augmenter(image, training=True), class_id),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.shuffle(min(len(samples), 2000), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=True)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def get_trainable_variables(detection_model: tf.Module) -> List[tf.Variable]:
    """
    Select trainable variables.

    We fine-tune the box predictor and feature extractor layers.
    """
    trainable_vars = []
    prefixes = [
        "WeightSharedConvolutionalBoxPredictor",
        "WeightSharedConvolutionalClassPredictor",
        "FeatureExtractor",
    ]

    for variable in detection_model.trainable_variables:
        if any(prefix in variable.name for prefix in prefixes):
            trainable_vars.append(variable)

    if not trainable_vars:
        trainable_vars = detection_model.trainable_variables

    return trainable_vars


def create_groundtruth_from_class_ids(
    class_id_batch: tf.Tensor,
    num_classes: int,
) -> Tuple[List[tf.Tensor], List[tf.Tensor]]:
    """
    Build groundtruth list format expected by Object Detection API.

    Returns:
        gt_boxes_list: list of [num_boxes, 4] tensors
        gt_classes_list: list of [num_boxes, num_classes] one-hot tensors
    """
    class_id_values = class_id_batch.numpy().tolist()

    gt_boxes_list: List[tf.Tensor] = []
    gt_classes_list: List[tf.Tensor] = []

    for class_id in class_id_values:
        gt_box = tf.constant([[0.0, 0.0, 1.0, 1.0]], dtype=tf.float32)
        one_hot = tf.one_hot([class_id - 1], depth=num_classes, dtype=tf.float32)
        gt_boxes_list.append(gt_box)
        gt_classes_list.append(one_hot)

    return gt_boxes_list, gt_classes_list


def evaluate_top1_accuracy(
    detection_model: tf.Module,
    val_samples: Sequence[Sample],
    batch_size: int,
) -> float:
    """
    Lightweight validation metric:
    - Run detector
    - Take top scoring detection class
    - Compare with sample class id

    This is a coarse metric used here for quick monitoring.
    """
    if not val_samples:
        return 0.0

    val_ds = make_tf_dataset(val_samples, batch_size=batch_size, augment=False, augmenter=None)

    correct = 0
    total = 0

    for images, class_ids in val_ds:
        preprocessed_images, shapes = detection_model.preprocess(images)
        prediction_dict = detection_model.predict(preprocessed_images, shapes)
        detections = detection_model.postprocess(prediction_dict, shapes)

        pred_classes = tf.cast(detections["detection_classes"][:, 0], tf.int32) + 1
        true_classes = tf.cast(class_ids, tf.int32)

        correct += int(tf.reduce_sum(tf.cast(tf.equal(pred_classes, true_classes), tf.int32)).numpy())
        total += int(images.shape[0])

    return float(correct) / max(total, 1)


class ExportModule(tf.Module):
    def __init__(self, detection_model: tf.Module):
        super().__init__()
        self.detection_model = detection_model

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, 320, 320, 3], dtype=tf.float32)])
    def detect(self, images: tf.Tensor) -> Dict[str, tf.Tensor]:
        preprocessed_images, shapes = self.detection_model.preprocess(images)
        prediction_dict = self.detection_model.predict(preprocessed_images, shapes)
        detections = self.detection_model.postprocess(prediction_dict, shapes)
        return detections


def fine_tune_model(
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    num_classes: int,
    model_dir: Path,
    output_dir: Path,
    batch_size: int,
    epochs: int,
    learning_rate: float,
) -> Path:
    """
    Fine-tune SSD MobileNet V2 FPNLite using TensorFlow Object Detection API.
    Returns exported SavedModel path.
    """
    try:
        from object_detection.builders import model_builder
        from object_detection.utils import config_util
    except ImportError:
        print(
            "[INFO] 'object_detection' package not found. "
            "Falling back to classifier training backend (MobileNetV2)."
        )
        return fine_tune_classifier_model(
            train_samples=train_samples,
            val_samples=val_samples,
            num_classes=num_classes,
            output_dir=output_dir,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
        )

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    pretrained_dir = download_pretrained_model(MODEL_URL, model_dir)
    pipeline_config_path = pretrained_dir / "pipeline.config"

    configs = config_util.get_configs_from_pipeline_file(str(pipeline_config_path))
    model_config = configs["model"]
    model_config.ssd.num_classes = num_classes

    detection_model = model_builder.build(model_config=model_config, is_training=True)

    checkpoint_dir = pretrained_dir / "checkpoint"
    ckpt_path = tf.train.latest_checkpoint(str(checkpoint_dir))
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found in: {checkpoint_dir}")

    ckpt = tf.compat.v2.train.Checkpoint(model=detection_model)
    ckpt.restore(ckpt_path).expect_partial()
    print(f"Loaded pretrained checkpoint: {ckpt_path}")

    augmenter = build_augmentation_model()
    train_ds = make_tf_dataset(train_samples, batch_size=batch_size, augment=True, augmenter=augmenter)

    trainable_variables = get_trainable_variables(detection_model)
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    @tf.function
    def train_step(images: tf.Tensor, gt_boxes_list: List[tf.Tensor], gt_classes_list: List[tf.Tensor]) -> tf.Tensor:
        with tf.GradientTape() as tape:
            preprocessed_images, shapes = detection_model.preprocess(images)
            prediction_dict = detection_model.predict(preprocessed_images, shapes)
            detection_model.provide_groundtruth(
                groundtruth_boxes_list=gt_boxes_list,
                groundtruth_classes_list=gt_classes_list,
            )
            losses_dict = detection_model.loss(prediction_dict, shapes)
            total_loss = losses_dict["Loss/localization_loss"] + losses_dict["Loss/classification_loss"]

        gradients = tape.gradient(total_loss, trainable_variables)
        optimizer.apply_gradients(zip(gradients, trainable_variables))
        return total_loss

    best_val_acc = -1.0
    manager = tf.train.CheckpointManager(
        checkpoint=tf.train.Checkpoint(model=detection_model, optimizer=optimizer),
        directory=str(output_dir / "checkpoints"),
        max_to_keep=3,
    )

    for epoch in range(1, epochs + 1):
        epoch_losses = []
        for images, class_ids in train_ds:
            gt_boxes_list, gt_classes_list = create_groundtruth_from_class_ids(class_ids, num_classes)
            loss = train_step(images, gt_boxes_list, gt_classes_list)
            epoch_losses.append(float(loss.numpy()))

        train_loss = float(np.mean(epoch_losses)) if epoch_losses else float("inf")
        val_acc = evaluate_top1_accuracy(detection_model, val_samples, batch_size=batch_size)