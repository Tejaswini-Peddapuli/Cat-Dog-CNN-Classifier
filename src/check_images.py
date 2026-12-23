from pathlib import Path
import tensorflow as tf

dataset_path = Path("dataset/processed")

corrupted_images = []
valid_images = 0

for file in dataset_path.rglob("*"):
    if file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    try:
        image_bytes = tf.io.read_file(str(file))
        tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False
        )

        valid_images += 1

    except Exception as e:
        corrupted_images.append(file)
        print("Corrupted:", file)

print("\n========== IMAGE REPORT ==========")
print("Valid images:", valid_images)
print("Corrupted images:", len(corrupted_images))
print("\nImage checking completed!")