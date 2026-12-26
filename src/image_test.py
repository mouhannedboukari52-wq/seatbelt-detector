
import cv2
import sys

def process_image(image_path):

    # 1. Load image
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Could not load image.")
        return

    # 2. Get original dimensions
    height, width, channels = image.shape

    print("Original image:")
    print("Width:", width)
    print("Height:", height)
    print("Channels:", channels)

    # 3. Resize image
    resized = cv2.resize(image, (640, 480))

    # 4. Convert BGR to grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 5. Display original and processed images
    cv2.imshow("Original Image", resized)
    cv2.imshow("Grayscale Image", gray)

    print("Press Q to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python image_test.py path/to/image.jpg")
    else:
        process_image(sys.argv[1])
