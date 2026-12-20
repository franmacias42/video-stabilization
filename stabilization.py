
import numpy as np


def translate_image(image, dx, dy):
    """Move an image horizontally and vertically."""

    dx = int(round(dx))
    dy = int(round(dy))

    height, width = image.shape[:2]

    result = np.zeros_like(image)

    src_x1 = max(0, -dx)
    src_x2 = min(width, width - dx)

    src_y1 = max(0, -dy)
    src_y2 = min(height, height - dy)

    dst_x1 = max(0, dx)
    dst_x2 = min(width, width + dx)

    dst_y1 = max(0, dy)
    dst_y2 = min(height, height + dy)

    if src_x2 > src_x1 and src_y2 > src_y1:

        result[dst_y1:dst_y2, dst_x1:dst_x2] = (
            image[src_y1:src_y2, src_x1:src_x2]
        )

    return result


def compensate_motion(image, motion_x, motion_y):
    """Correct the movement of the camera."""

    return translate_image(
        image,
        -motion_x,
        -motion_y
    )
