from pathlib import Path
from torchvision.datasets import FakeData

OUTPUT_FOLDER = Path("images")
NUMBER_OF_IMAGES = 100

OUTPUT_FOLDER.mkdir(exist_ok=True)

dataset = FakeData(
    size=NUMBER_OF_IMAGES,
    image_size=(3,128,128),
    transform=None
)

for i in range(NUMBER_OF_IMAGES):
    image, _ = dataset[i]
    image.save(
        OUTPUT_FOLDER / f"image_{i:03d}.png"
    )

print("done")