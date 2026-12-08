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
