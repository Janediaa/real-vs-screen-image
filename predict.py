import sys
from utils import load_image
from classifier import predict


def main():
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>", file=sys.stderr)
        sys.exit(1)

    img = load_image(sys.argv[1])
    score = predict(img)
    print(f"{score:.2f}")



if __name__ == "__main__":
    main()
