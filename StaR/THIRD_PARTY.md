# Third-party code, assets and licenses

## Code in this repository

`star/third_party/resnet_nodown.py` and `star/third_party/corvi_augment.py`
are adapted from `resnet_mod.py` and `processing.py` of the DMimageDetection
training code (Apache-2.0, Copyright 2024 GRIP-UNINA) and reduced to the
parts this repository uses. The augmentation follows the operation order of
the AlignedForensics training code. Both files stay under Apache-2.0. The
license text is in `star/third_party/LICENSE-APACHE-2.0`.

## Sources and licenses

License names are those published by the linked sources. Check the current
terms before use. "None stated" means the page carries no license file or
license field, in which case no permission can be assumed. This repository
redistributes none of these datasets or checkpoints. The images inside them
(COCO, ImageNet, LSUN and others) keep the terms of their own
sources.

| Asset | Source | License as stated |
|---|---|---|
| Corvi-LDM training set, ResNet-50-NoDown and augmentation code (DMimageDetection) | https://github.com/grip-unina/DMimageDetection | Apache-2.0 (code); no separate license given for the training-set archive |
| GenImage | https://github.com/GenImage-Dataset/GenImage | CC BY-NC-SA 4.0 with additional dataset terms |
| Synthbuster (generated images) | https://zenodo.org/records/10066460 | CC BY-NC-SA 4.0 |
| RAISE-1k (Synthbuster real images) | http://loki.disi.unitn.it/RAISE/download.html | Non-commercial research and educational purposes |
| WildRF | https://github.com/barcavia/RealTime-DeepfakeDetection-in-the-RealWorld | Software Research License (Yissum), research use only |
| COCOAI (Defactify image dataset) | https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset | None stated |
| LDM-FakeDetect and the augmentation order (AlignedForensics) | https://github.com/AniSundar18/AlignedForensics (data: https://huggingface.co/datasets/AniSundar18/LDMFakeDetect) | Apache-2.0 (training code); none stated for the data |
| Chameleon and AIDE | https://github.com/shilinyan99/AIDE | MIT (code); Chameleon is for academic research only |
| CommunityForensics, CompEval split | https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval | CC BY-NC-SA 4.0, non-commercial research and educational purposes only |
| CNNDetection (CNNSpot, ProGAN images) | https://github.com/peterwang512/CNNDetection | CC BY-NC-SA 4.0 |
| EFFORT | https://github.com/YZY-stack/Effort-AIGI-Detection | CC BY-NC 4.0 |
| CLIP ViT-L/14 weights | https://huggingface.co/openai/clip-vit-large-patch14 (code: https://github.com/openai/CLIP) | MIT (openai/CLIP repository); no license field on the hub page |
| torchvision ResNet-50 ImageNet V1 weights | https://github.com/pytorch/vision | BSD-3-Clause |
| UnivFD | https://github.com/WisconsinAIVision/UniversalFakeDetect | MIT |
| NPR | https://github.com/chuangchuangtan/NPR-DeepfakeDetection | None stated |
| DRCT | https://github.com/beibuwandeluori/DRCT | None stated |

The released detectors of Table 1 of the paper (CNNSpot, UnivFD, NPR, AIDE,
DRCT) are evaluated with their public checkpoints and evaluation code, which
are not part of this repository.
