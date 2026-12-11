"""Учебный генератор изображения по частоте светлых пикселей."""

import argparse
from pathlib import Path
from random import Random

from PIL import Image


SIZE = 4
TRAIN_POSITIONS = ((0, 0), (1, 2), (3, 3))


def estimate_pixel_probabilities(positions):
    images = [
        [int((x, y) == position) for y in range(SIZE) for x in range(SIZE)]
        for position in positions
    ]
    return [sum(column) / len(images) for column in zip(*images)]


def sample_pixels(probabilities, seed):
    random = Random(seed)
    return [255 if random.random() < probability else 0 for probability in probabilities]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("generated_image.png"))
    args = parser.parse_args()
    probabilities = estimate_pixel_probabilities(TRAIN_POSITIONS)
    pixels = sample_pixels(probabilities, args.seed)
    image = Image.new("L", (SIZE, SIZE))
    image.putdata(pixels)
    image.resize((160, 160), Image.Resampling.NEAREST).save(args.output)
    print("Светлых клеток:", sum(value > 0 for value in pixels))
    print("Изображение:", args.output)


if __name__ == "__main__":
    main()
