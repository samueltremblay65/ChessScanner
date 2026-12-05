
import cv2
from pathlib import Path

from board_detection import order_corners, detect_board_auto, detect_board_manual, display_results


def load_image():
    image_folder = Path(__file__).parent.parent / "img"

    extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

    for extension in extensions:
        images = list(image_folder.glob(f"*{extension}"))
        if images:
            image = cv2.imread(str(images[0]))
            if image is not None:
                print(f"Loaded image: {images[0].name}")
                return image

    raise FileNotFoundError("No valid image found in the img folder.")


def main():
    image_folder = Path(__file__).parent.parent / "img"
    extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

    image_paths = sorted(
        path for path in image_folder.iterdir()
        if path.suffix.lower() in extensions
    )

    if not image_paths:
        print("No images found in the img folder.")
        return

    for index, image_path in enumerate(image_paths):
        print(f"\nImage {index + 1}/{len(image_paths)}: {image_path.name}")

        image = cv2.imread(str(image_path))

        if image is None:
            print("Could not load image. Skipping.")
            continue

        print("Attempting automatic board detection...")

        corners, edges = detect_board_auto(image)

        if corners is None:
            print("Automatic detection failed.")
            print("Please select the four board corners manually.")

            corners = detect_board_manual(image)

            if corners is None:
                print("Board selection cancelled. Skipping image.")
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 50, 150)

        print("Board detected successfully.")
        print("Board corners:")
        print(corners)

        display_results(image, corners, edges)

    print("\nFinished processing all images.")


if __name__ == "__main__":
    main()
