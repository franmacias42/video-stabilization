
import numpy as np


def box_sum(image, window_size):
    """Calculate the sum inside each local window."""

    radius = window_size // 2

    padded = np.pad(
        image,
        ((radius, radius), (radius, radius)),
        mode="constant"
    )

    integral = np.pad(
        padded.cumsum(axis=0).cumsum(axis=1),
        ((1, 0), (1, 0))
    )

    result = (
        integral[window_size:, window_size:]
        - integral[:-window_size, window_size:]
        - integral[window_size:, :-window_size]
        + integral[:-window_size, :-window_size]
    )

    return result


def harris_response(image, k=0.04, window_size=5):
    """Calculate the Harris response of an image."""

    if image.ndim != 2:
        raise ValueError("The image must be grayscale.")

    if window_size % 2 == 0:
        raise ValueError("Window size must be odd.")

    image = image.astype(np.float64)

    # Calculate image gradients
    iy, ix = np.gradient(image)

    ix2 = ix * ix
    iy2 = iy * iy
    ixy = ix * iy

    sxx = box_sum(ix2, window_size)
    syy = box_sum(iy2, window_size)
    sxy = box_sum(ixy, window_size)

    determinant = sxx * syy - sxy ** 2
    trace = sxx + syy

    response = determinant - k * trace ** 2

    return response


def detect_harris_corners(
    image,
    k=0.04,
    window_size=5,
    threshold_rel=0.01,
    min_distance=8,
    max_corners=300
):
    """Find the main corners in an image."""

    response = harris_response(image, k, window_size)

    if response.max() <= 0:
        return np.empty((0, 2), dtype=int), response

    threshold = threshold_rel * response.max()

    radius = min_distance // 2

    padded = np.pad(
        response,
        ((radius, radius), (radius, radius)),
        mode="constant",
        constant_values=-np.inf
    )

    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        (2 * radius + 1, 2 * radius + 1)
    )

    local_max = response == windows.max(axis=(-2, -1))

    candidates = np.argwhere(
        (response > threshold) & local_max
    )

    strengths = response[candidates[:, 0], candidates[:, 1]]
    order = np.argsort(strengths)[::-1]

    corners = []

    for index in order:
        y, x = candidates[index]

        # Avoid points that are too close
        if all(
            (x - cx) ** 2 + (y - cy) ** 2 >= min_distance ** 2
            for cx, cy in corners
        ):
            corners.append((x, y))

        if len(corners) >= max_corners:
            break

    return np.array(corners, dtype=int).reshape(-1, 2), response
