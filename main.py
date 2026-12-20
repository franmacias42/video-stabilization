import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

from feature_detection import detect_harris_corners
from feature_matching import match_features, estimate_motion
from stabilization import translate_image, compensate_motion


# Load the test image
image_path = Path(__file__).resolve().parent / "test_images" / "landscape.jpg"

if not image_path.exists():
    raise FileNotFoundError("Image not found.")

image = Image.open(image_path)
image = image.convert("L")
image = image.resize((640, 427))

image1 = np.array(image, dtype=np.float32) / 255.0


# Create a second image with camera movement
true_dx = 8
true_dy = 5

image2 = translate_image(image1, true_dx, true_dy)


# Detect corners in both images
corners1, response1 = detect_harris_corners(image1)
corners2, response2 = detect_harris_corners(image2)


# Find matching points
matches = match_features(
    image1,
    corners1,
    image2,
    corners2
)

if len(matches) == 0:
    raise RuntimeError("No matching points found.")

# Estimate camera movement
estimated_dx, estimated_dy = estimate_motion(matches)

print("True horizontal movement:", true_dx)
print("True vertical movement:", true_dy)

print("Estimated horizontal movement:", estimated_dx)
print("Estimated vertical movement:", estimated_dy)

print("Number of matches:", len(matches))


# Stabilize the second image
stabilized_image = compensate_motion(
    image2,
    estimated_dx,
    estimated_dy
)


# Compare the images
dx = int(round(estimated_dx))
dy = int(round(estimated_dy))

height, width = image1.shape

crop_x1 = max(0, -dx)
crop_x2 = min(width, width - dx)

crop_y1 = max(0, -dy)
crop_y2 = min(height, height - dy)

reference = image1[crop_y1:crop_y2, crop_x1:crop_x2]
original = image2[crop_y1:crop_y2, crop_x1:crop_x2]
stabilized = stabilized_image[crop_y1:crop_y2, crop_x1:crop_x2]

error_before = np.mean(np.abs(reference - original))
error_after = np.mean(np.abs(reference - stabilized))

print("Error before stabilization:", error_before)
print("Error after stabilization:", error_after)


# Show the results
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].imshow(image1, cmap="gray")
axes[0, 0].scatter(
    corners1[:, 0], corners1[:, 1],
    color="red", s=8
)
axes[0, 0].set_title("First Image")

axes[0, 1].imshow(image2, cmap="gray")
axes[0, 1].scatter(
    corners2[:, 0], corners2[:, 1],
    color="red", s=8
)
axes[0, 1].set_title("Second Image")


# Show matching points
combined = np.concatenate((image1, image2), axis=1)

axes[1, 0].imshow(combined, cmap="gray")

for x1, y1, x2, y2 in matches[:40]:
    axes[1, 0].plot(
        [x1, x2 + width],
        [y1, y2],
        color="lime",
        linewidth=0.7
    )

axes[1, 0].set_title("Feature Matching")


# Show the stabilized image
axes[1, 1].imshow(stabilized_image, cmap="gray")
axes[1, 1].set_title("Stabilized Image")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plt.show()
