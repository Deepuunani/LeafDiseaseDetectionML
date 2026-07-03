import cv2
import numpy as np

from skimage.feature import (
    hog,
    local_binary_pattern
)

IMG_SIZE = 128

LBP_POINTS = 24
LBP_RADIUS = 3


def extract_features(image_path):

    image = cv2.imread(image_path)

    if image is None:
        return None

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    features = []

    # ==========================
    # RGB Histogram
    # ==========================

    for channel in range(3):

        hist = cv2.calcHist(
            [rgb],
            [channel],
            None,
            [32],
            [0,256]
        )

        hist = cv2.normalize(
            hist,
            hist
        ).flatten()

        features.extend(hist)
            # ==========================
    # HOG Features
    # ==========================

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True
    )

    features.extend(hog_features)

    # ==========================
    # LBP Features
    # ==========================

    lbp = local_binary_pattern(
        gray,
        P=LBP_POINTS,
        R=LBP_RADIUS,
        method="uniform"
    )

    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, LBP_POINTS + 3),
        range=(0, LBP_POINTS + 2)
    )

    lbp_hist = lbp_hist.astype("float")

    lbp_hist /= (lbp_hist.sum() + 1e-6)

    features.extend(lbp_hist)

    return np.array(
        features,
        dtype=np.float32
    )