# SAGE: Semantic-Agnostic Image Embedding for Generalized AI-Generated Image Detection

Seongho Kim, Jaehyun Choi, Dahye Kim, Sungwon Yi, and Jang-Ho Choi · NeurIPS 2026 · [Paper on OpenReview](https://openreview.net/forum?id=sCLdMcBvzN)

SAGE trains a detector to distinguish real photographs from AI-generated images across generators. During training, captions help the model learn which aspects of an image embedding are associated with its content. At inference, a learned global anchor takes the place of the caption, so the detector needs only the image.
