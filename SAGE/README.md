# SAGE: Semantic-Agnostic Image Embedding for Generalized AI-Generated Image Detection

Seongho Kim, Jaehyun Choi, Dahye Kim, Sungwon Yi, and Jang-Ho Choi · NeurIPS 2026 · [Paper on OpenReview](https://openreview.net/forum?id=sCLdMcBvzN)

SAGE trains a detector to distinguish real photographs from AI-generated images across generators. During training, captions help the model learn which aspects of an image embedding are associated with its content. At inference, a learned global anchor takes the place of the caption, so the detector needs only the image.

## Installation

From the DeepfakeDetector repository root, enter the SAGE directory, create and activate a Conda environment, and install the project dependencies with pip. This example uses Python 3.11.

```bash
cd SAGE
conda create -n sage python=3.11 pip -y
conda activate sage
python -m pip install -r requirements.txt
```

Training uses CUDA when PyTorch detects it and falls back to the CPU otherwise. The default backbone is OpenCLIP `ViT-L-14` with OpenAI pretrained weights. The first run needs access to those weights, either locally cached or available to download.

## Prepare the data

Start with prepared real images, generated images, and training captions. The paper pairs COCO photographs with their SDXL reconstructions so that both images in each pair share the same captions.

Set the six paths in [configs/default.yaml](configs/default.yaml). Replace the example paths below with your own.

```yaml
paths:
  metadata: "/path/to/dataset/train/metadata.json"
  real_dir: "/path/to/dataset/train/real"
  fake_dir: "/path/to/dataset/train/generated"
  val_real_dir: "/path/to/dataset/val/real"
  val_fake_dir: "/path/to/dataset/val/generated"
  output_dir: "/path/to/training_runs"
```

**Training.** Supply a JSON array with one record per real/generated pair. Save both images under the same relative filename in their respective directories. For the example below, the loader looks for `000042.jpg` in both `real_dir` and `fake_dir`. It assigns label `0` to the real image and `1` to the generated image.

```json
[
  {
    "image_id": 42,
    "file_name": "000042.jpg",
    "captions": [
      "A bicycle leans against a brick wall.",
      "A parked bicycle beside a building."
    ]
  }
]
```

Each record needs at least one caption. On each visit to a training image, the loader randomly selects one of its first five captions. A missing file is skipped independently in each directory.

**Validation.** Put held-out real images in `val_real_dir` and held-out images produced by the same generation method in `val_fake_dir`. Validation uses the folder labels and requires only images. The loader searches both folders recursively and stops before training if any validation file is byte-identical to a training image, even under a different filename.

## Train

After filling in the paths, launch training from the SAGE directory.

```bash
python train.py
```

To use a separate configuration, copy the default YAML, edit the copy, and select it with `--config`.

```bash
cp configs/default.yaml configs/local.yaml
python train.py --config configs/local.yaml
```

The default run uses AdamW with a learning rate of `1e-4`, weight decay of `0.01`, and a batch size of `256`. It trains for 50 epochs with 5 warmup epochs followed by cosine decay. For a small dataset, set `training.batch_size` to a value that fits in memory and yields at least one full training batch. The loader drops the last incomplete training batch.

## What the model learns

The frozen CLIP encoders process the current batch of images and caption tokens. SAGE subtracts the paired caption embedding from the image embedding in one branch and a randomly initialized, learnable global anchor in the other. Both branches share a projection MLP and a SoftTriple classifier with two centers per class by default.

Cross-entropy trains both branches to detect generated images. Two consistency terms align their per-image embeddings and their real-to-generated class-mean differences. A linear HSIC term penalizes dependence between the anchor-branch representation and the paired caption embedding. Validation uses only the anchor branch and scores each image by its softmax probability for class `1`.

**Normalization in this release.** The paper describes L2 normalization of the residual before projection and of the embedding after projection. In this implementation, the image and caption or anchor vectors are L2-normalized before subtraction. The shared MLP receives the resulting residual directly, and its output is L2-normalized. [Model implementation](models/decompose_model.py) · [Training losses](utils/losses.py)

## Checkpoints and logs

Each run creates a new subdirectory under `paths.output_dir`. Validation runs after every epoch. When validation ROC AUC improves, the trainer saves both a full and a lightweight checkpoint for that epoch.

| File | Contents |
| --- | --- |
| `best_model_ep<N>.pt` | Full model weights, optimizer state, configuration, and validation metrics at the improved epoch |
| `best_model_light_ep<N>.pt` | SAGE weights and buffers, configuration, and validation metrics. Use the matching pretrained CLIP backbone when loading this checkpoint. |
| `final_model.pt` | Full model weights and configuration from the last epoch |
| `config.yaml` | Configuration used for the run |
| `history.json` | Per-epoch training and validation losses and metrics |
| `train.log` | Training progress, validation scores, and checkpoint events |
