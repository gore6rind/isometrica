import numpy as np
import cv2
import os

BLOCK_SIZE = 16

# Load the block mask
block_map = cv2.imread("sprites/block map.png")

# Output folder
OUTPUT_DIR = "output_blocks"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def convert_isometric(top, left, right):
    # Create transparent BGRA image
    out = np.zeros((31, 32, 4), dtype=np.uint8)

    # Isometric transform matrix
    M = np.float32([
        [1.0, -1.0],
        [0.5,  0.5]
    ])

    M_inv = np.linalg.inv(M)

    # -----------------------------
    # Draw top face
    # -----------------------------
    for y in range(31):
        for x in range(32):

            # Use mask image to determine valid pixels
            if block_map[y, x, 1] > 0:

                sample_pos = M_inv @ np.asarray([x - 16, y])

                sx = int(sample_pos[0] + 0.5)
                sy = int(sample_pos[1] + 0.5)

                # Clamp
                sx = max(0, min(15, sx))
                sy = max(0, min(15, sy))

                # OpenCV uses BGR
                b, g, r = top[sy, sx]

                out[y, x] = [b, g, r, 255]

    # -----------------------------
    # Draw left face
    # -----------------------------
    for i in range(8):
        x = 2 * i

        for yy in range(16):
            for xx in range(2):

                dst_y = 8 + i + yy
                dst_x = x + xx

                b, g, r = left[yy, x + xx]

                out[dst_y, dst_x] = [b, g, r, 255]

    # -----------------------------
    # Draw right face
    # -----------------------------
    for i in range(8):
        x = 2 * i

        for yy in range(16):
            for xx in range(2):

                dst_y = 15 - i + yy
                dst_x = 16 + x + xx

                b, g, r = right[yy, x + xx]

                out[dst_y, dst_x] = [b, g, r, 255]

    return out


# -----------------------------------
# Load texture atlas
# -----------------------------------

texture_map = cv2.imread("sprites/TextureMap.png", cv2.IMREAD_UNCHANGED)

if texture_map is None:
    print("Could not load sprites/TextureMap.png")
    exit()

# Remove fully transparent pixels
if texture_map.shape[2] == 4:
    texture_map[:, :, 0][texture_map[:, :, 3] == 0] = 0
    texture_map[:, :, 1][texture_map[:, :, 3] == 0] = 0
    texture_map[:, :, 2][texture_map[:, :, 3] == 0] = 0

# Keep only BGR channels
texture_map = texture_map[:, :, :3]

h, w, _ = texture_map.shape

block_index = 0

# -----------------------------------
# Process textures
# -----------------------------------

for x in range(0, w, BLOCK_SIZE):

    texture = texture_map[:, x:x + BLOCK_SIZE]

    # Stop if empty
    if np.sum(texture) == 0:
        break

    # Split into faces
    top = texture[:BLOCK_SIZE]
    left = texture[BLOCK_SIZE:2 * BLOCK_SIZE]
    right = texture[2 * BLOCK_SIZE:]

    # Generate isometric block
    isometric = convert_isometric(top, left, right)

    # Save PNG
    output_path = os.path.join(
        OUTPUT_DIR,
        f"block_{block_index}.png"
    )

    cv2.imwrite(output_path, isometric)

    print(f"Saved: {output_path}")

    # Preview window
    cv2.imshow("Isometric Block", isometric)
    cv2.waitKey(1)

    block_index += 1

print("\nDone!")
cv2.waitKey(0)
cv2.destroyAllWindows()