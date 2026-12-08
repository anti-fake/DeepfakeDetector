import random
from io import BytesIO

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def gaussian_blur(img: Image.Image, sigma_range=(0.0, 3.0)) -> Image.Image:
    sigma = random.uniform(*sigma_range)
    arr = np.array(img)
    for c in range(arr.shape[2]):
        gaussian_filter(arr[:, :, c], output=arr[:, :, c], sigma=sigma)
    return Image.fromarray(arr)
