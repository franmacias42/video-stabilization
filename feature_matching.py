
import numpy as np


def describe_patches(image, corners, patch_size=11):
    """Create a descriptor for each corner."""

    radius = patch_size // 2

    descriptors = []
    valid_corners = []

    height, width = image.shape

    for x, y in corners:

        if (x < radius or y < radius or
                x >= width - radius or y >= height - radius):
            continue

        patch = image[
            y - radius:y + radius + 1,
            x - radius:x + radius + 1
        ].astype(np.float64)

        descriptor = patch.flatten()
        descriptor -= descriptor.mean()

        norm = np.linalg.norm(descriptor)

        if norm < 1e-8:
            continue

        descriptor /= norm

        descriptors.append(descriptor)
        valid_corners.append((x, y))

    return (
        np.array(descriptors),
        np.array(valid_corners, dtype=int).reshape(-1, 2)
    )


def match_features(image1, corners1, image2, corners2,
                   patch_size=11, ratio=0.85):
    """Find matching points between two images."""

    if patch_size % 2 == 0:
        raise ValueError("Patch size must be odd.")

    desc1, points1 = describe_patches(
        image1, corners1, patch_size
    )

    desc2, points2 = describe_patches(
        image2, corners2, patch_size
    )

    if len(desc1) == 0 or len(desc2) < 2:
        return np.empty((0, 4), dtype=int)

    # Compare all descriptors
    distances = 2 - 2 * (desc1 @ desc2.T)
    distances = np.maximum(distances, 0)

    sorted_indices = np.argsort(distances, axis=1)

    best_matches = sorted_indices[:, 0]

    best_distances = distances[
        np.arange(len(desc1)), best_matches
    ]

    second_distances = distances[
        np.arange(len(desc1)), sorted_indices[:, 1]
    ]

    reverse_matches = np.argmin(distances, axis=0)

    matches = []

    for i, j in enumerate(best_matches):

        ratio_test = (
            best_distances[i] <
            ratio ** 2 * second_distances[i]
        )

        mutual_match = reverse_matches[j] == i

        if ratio_test and mutual_match:

            x1, y1 = points1[i]
            x2, y2 = points2[j]

            matches.append([x1, y1, x2, y2])

    return np.array(matches, dtype=int).reshape(-1, 4)


def estimate_motion(matches):
    """Calculate the average movement between two images."""

    if len(matches) == 0:
        raise ValueError("No matching points found.")

    dx = np.mean(matches[:, 2] - matches[:, 0])
    dy = np.mean(matches[:, 3] - matches[:, 1])

    return float(dx), float(dy)
