from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms


# ============================================================
# 1. Basic settings
# ============================================================

# The folder containing this main.py file
BASE_FOLDER = Path(__file__).resolve().parent

# Images are stored in:
# vae_project/images
IMAGE_FOLDER = BASE_FOLDER / "images"

# Results are stored in:
# vae_project/outputs
OUTPUT_FOLDER = BASE_FOLDER / "outputs"

IMAGE_SIZE = 128
LATENT_DIM = 32
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3

TRAIN_RATIO = 0.8

# A latent dimension is considered active when
# the variance of its mu values is larger than this threshold.
ACTIVE_THRESHOLD = 0.01

OUTPUT_FOLDER.mkdir(exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# 2. Image dataset
# ============================================================

class ImageFolderDataset(Dataset):
    def __init__(self, folder):
        extensions = {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp"
        }

        self.image_paths = [
            path
            for path in folder.rglob("*")
            if path.suffix.lower() in extensions
        ]

        self.image_paths.sort()

        if len(self.image_paths) == 0:
            raise RuntimeError(
                f"No images were found in: {folder.resolve()}"
            )

        self.transform = transforms.Compose([
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            ),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]

        image = Image.open(
            image_path
        ).convert("RGB")

        image = self.transform(image)

        return image


# ============================================================
# 3. Load and split the dataset
# ============================================================

dataset = ImageFolderDataset(
    IMAGE_FOLDER
)

if len(dataset) < 2:
    raise RuntimeError(
        "At least 2 images are required."
    )

train_size = int(
    TRAIN_RATIO * len(dataset)
)

validation_size = (
    len(dataset) - train_size
)

if train_size == 0:
    train_size = 1
    validation_size = len(dataset) - 1

if validation_size == 0:
    validation_size = 1
    train_size = len(dataset) - 1

# Fixed seed:
# The same images will be assigned to training and validation
# every time the program runs.
split_generator = torch.Generator().manual_seed(42)

train_dataset, validation_dataset = random_split(
    dataset,
    [train_size, validation_size],
    generator=split_generator
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(
    "Total number of images:",
    len(dataset)
)

print(
    "Training images:",
    len(train_dataset)
)

print(
    "Validation images:",
    len(validation_dataset)
)


# ============================================================
# 4. VAE model
# ============================================================

class VAE(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(
                3,
                32,
                4,
                2,
                1
            ),
            nn.ReLU(),

            nn.Conv2d(
                32,
                64,
                4,
                2,
                1
            ),
            nn.ReLU(),

            nn.Conv2d(
                64,
                128,
                4,
                2,
                1
            ),
            nn.ReLU(),

            nn.Conv2d(
                128,
                256,
                4,
                2,
                1
            ),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(
            256 * 8 * 8,
            latent_dim
        )

        self.fc_logvar = nn.Linear(
            256 * 8 * 8,
            latent_dim
        )

        self.decoder_input = nn.Linear(
            latent_dim,
            256 * 8 * 8
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                256,
                128,
                4,
                2,
                1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                128,
                64,
                4,
                2,
                1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                64,
                32,
                4,
                2,
                1
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                32,
                3,
                4,
                2,
                1
            ),
            nn.Sigmoid()
        )

    def encode(self, x):
        hidden = self.encoder(x)

        hidden = hidden.view(
            hidden.size(0),
            -1
        )

        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)

        return mu, logvar

    def reparameterize(
        self,
        mu,
        logvar
    ):
        std = torch.exp(
            0.5 * logvar
        )

        epsilon = torch.randn_like(
            std
        )

        z = mu + epsilon * std

        return z

    def decode(self, z):
        hidden = self.decoder_input(z)

        hidden = hidden.view(
            -1,
            256,
            8,
            8
        )

        reconstructed = self.decoder(
            hidden
        )

        return reconstructed

    def forward(self, x):
        mu, logvar = self.encode(x)

        z = self.reparameterize(
            mu,
            logvar
        )

        reconstructed = self.decode(z)

        return reconstructed, mu, logvar


model = VAE(
    LATENT_DIM
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# 5. VAE loss
# ============================================================

def vae_loss(
    reconstructed,
    original,
    mu,
    logvar
):
    reconstruction_loss = F.mse_loss(
        reconstructed,
        original,
        reduction="sum"
    )

    kl_loss = -0.5 * torch.sum(
        1
        + logvar
        - mu.pow(2)
        - logvar.exp()
    )

    total_loss = (
        reconstruction_loss
        + kl_loss
    )

    return total_loss


# ============================================================
# 6. Train the VAE
# ============================================================

def train():
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0.0

        for images in train_loader:
            images = images.to(device)

            optimizer.zero_grad()

            reconstructed, mu, logvar = model(
                images
            )

            loss = vae_loss(
                reconstructed,
                images,
                mu,
                logvar
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = (
            total_loss
            / len(train_dataset)
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"loss: {average_loss:.4f}"
        )

    model_path = (
        OUTPUT_FOLDER
        / "vae_32d.pth"
    )

    torch.save(
        model.state_dict(),
        model_path
    )

    print(
        "Model saved:",
        model_path
    )


# ============================================================
# 7. Collect mu and posterior variance
# ============================================================

def collect_validation_latent_values():
    model.eval()

    mu_list = []
    posterior_variance_list = []

    with torch.no_grad():
        for images in validation_loader:
            images = images.to(device)

            mu, logvar = model.encode(
                images
            )

            posterior_variance = torch.exp(
                logvar
            )

            mu_list.append(
                mu.cpu()
            )

            posterior_variance_list.append(
                posterior_variance.cpu()
            )

    mu_all = torch.cat(
        mu_list,
        dim=0
    ).numpy()

    posterior_variance_all = torch.cat(
        posterior_variance_list,
        dim=0
    ).numpy()

    print(
        "Validation mu shape:",
        mu_all.shape
    )

    print(
        "Validation posterior variance shape:",
        posterior_variance_all.shape
    )

    return (
        mu_all,
        posterior_variance_all
    )


# ============================================================
# 8. Save a matrix as CSV
# ============================================================

def save_matrix_csv(
    matrix,
    filename,
    column_prefix
):
    file_path = (
        OUTPUT_FOLDER
        / filename
    )

    header = [
        f"{column_prefix}_{dimension + 1}"
        for dimension in range(
            matrix.shape[1]
        )
    ]

    np.savetxt(
        file_path,
        matrix,
        delimiter=",",
        header=",".join(header),
        comments=""
    )

    print(
        "Saved:",
        file_path
    )


# ============================================================
# 9. Original correlation heatmap function
# ============================================================

def save_heatmap(
    matrix,
    title,
    filename
):
    plt.figure(
        figsize=(10, 8)
    )

    plt.imshow(
        matrix,
        vmin=-1,
        vmax=1
    )

    plt.colorbar(
        label="Pearson correlation"
    )

    plt.xlabel(
        "Latent dimension"
    )

    plt.ylabel(
        "Latent dimension"
    )

    plt.title(title)

    plt.tight_layout()

    plt.savefig(
        filename,
        dpi=300
    )

    plt.close()

    print(
        "Saved:",
        filename
    )


# ============================================================
# 10. Analyze active dimensions
# ============================================================

def analyze_active_dimensions(
    mu_all
):
    # Calculate one variance for each of the 32 mu dimensions.
    latent_mu_variance = np.var(
        mu_all,
        axis=0
    )

    active_mask = (
        latent_mu_variance
        > ACTIVE_THRESHOLD
    )

    active_count = int(
        np.sum(active_mask)
    )

    print()
    print(
        "=============================="
    )

    print(
        "Active dimension analysis"
    )

    print(
        "=============================="
    )

    for dimension in range(
        LATENT_DIM
    ):
        if active_mask[dimension]:
            status = "active"
        else:
            status = "inactive"

        print(
            f"Dimension {dimension + 1:2d}: "
            f"variance = "
            f"{latent_mu_variance[dimension]:.6f}, "
            f"{status}"
        )

    print()

    print(
        f"Active dimensions: "
        f"{active_count}/{LATENT_DIM}"
    )

    print(
        f"Threshold: "
        f"{ACTIVE_THRESHOLD}"
    )

    return (
        latent_mu_variance,
        active_mask,
        active_count
    )


# ============================================================
# 11. Save active dimension CSV
# ============================================================

def save_active_dimension_csv(
    latent_mu_variance,
    active_mask
):
    file_path = (
        OUTPUT_FOLDER
        / "latent_mu_variance.csv"
    )

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:
        writer = csv.writer(
            csv_file
        )

        writer.writerow([
            "latent_dimension",
            "mu_variance",
            "active"
        ])

        for dimension in range(
            LATENT_DIM
        ):
            writer.writerow([
                dimension + 1,
                latent_mu_variance[
                    dimension
                ],
                bool(
                    active_mask[
                        dimension
                    ]
                )
            ])

    print(
        "Saved:",
        file_path
    )


# ============================================================
# 12. Save active dimension text
# ============================================================

def save_active_dimension_result(
    active_count,
    latent_mu_variance
):
    file_path = (
        OUTPUT_FOLDER
        / "active_dimensions.txt"
    )

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as result_file:
        result_file.write(
            f"Total latent dimensions: "
            f"{LATENT_DIM}\n"
        )

        result_file.write(
            f"Active threshold: "
            f"{ACTIVE_THRESHOLD}\n"
        )

        result_file.write(
            f"Active dimensions: "
            f"{active_count}/{LATENT_DIM}\n\n"
        )

        for dimension, variance in enumerate(
            latent_mu_variance,
            start=1
        ):
            if variance > ACTIVE_THRESHOLD:
                status = "active"
            else:
                status = "inactive"

            result_file.write(
                f"Dimension {dimension}: "
                f"{variance:.6f}, "
                f"{status}\n"
            )

    print(
        "Saved:",
        file_path
    )


# ============================================================
# 13. Save latent mu variance bar chart
# ============================================================

def save_latent_variance_plot(
    latent_mu_variance
):
    file_path = (
        OUTPUT_FOLDER
        / "latent_mu_variance.png"
    )

    dimensions = np.arange(
        1,
        LATENT_DIM + 1
    )

    plt.figure(
        figsize=(12, 6)
    )

    plt.bar(
        dimensions,
        latent_mu_variance
    )

    plt.axhline(
        y=ACTIVE_THRESHOLD,
        linestyle="--",
        label=(
            f"Active threshold = "
            f"{ACTIVE_THRESHOLD}"
        )
    )

    plt.xlabel(
        "Latent dimension"
    )

    plt.ylabel(
        "Variance of mu"
    )

    plt.title(
        "Variance of 32 Latent Mu Dimensions"
    )

    plt.xticks(
        dimensions
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        file_path,
        dpi=300
    )

    plt.close()

    print(
        "Saved:",
        file_path
    )


# ============================================================
# 14. Main function
# ============================================================

def main():
    # -----------------------------------------
    # Train the VAE
    # -----------------------------------------

    train()

    # -----------------------------------------
    # Get validation mu and posterior variance
    # -----------------------------------------

    (
        mu_all,
        posterior_variance_all
    ) = collect_validation_latent_values()

    # -----------------------------------------
    # Save raw validation values
    # -----------------------------------------

    save_matrix_csv(
        mu_all,
        "validation_mu_values.csv",
        "mu"
    )

    save_matrix_csv(
        posterior_variance_all,
        "validation_posterior_variance_values.csv",
        "variance"
    )

    # -----------------------------------------
    # Calculate correlation matrices
    # -----------------------------------------

    mu_correlation = np.corrcoef(
        mu_all,
        rowvar=False
    )

    posterior_variance_correlation = np.corrcoef(
        posterior_variance_all,
        rowvar=False
    )

    # Avoid NaN values if one dimension has zero variance.
    mu_correlation = np.nan_to_num(
        mu_correlation,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    posterior_variance_correlation = np.nan_to_num(
        posterior_variance_correlation,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # -----------------------------------------
    # Save correlation matrices as CSV
    # -----------------------------------------

    mu_correlation_csv = (
        OUTPUT_FOLDER
        / "mu_correlation.csv"
    )

    np.savetxt(
        mu_correlation_csv,
        mu_correlation,
        delimiter=","
    )

    print(
        "Saved:",
        mu_correlation_csv
    )

    posterior_variance_correlation_csv = (
        OUTPUT_FOLDER
        / "posterior_variance_correlation.csv"
    )

    np.savetxt(
        posterior_variance_correlation_csv,
        posterior_variance_correlation,
        delimiter=","
    )

    print(
        "Saved:",
        posterior_variance_correlation_csv
    )

    # -----------------------------------------
    # Save correlation heatmaps
    # -----------------------------------------

    save_heatmap(
        mu_correlation,
        "Correlation Between 32 Mu Dimensions",
        OUTPUT_FOLDER
        / "mu_correlation.png"
    )

    save_heatmap(
        posterior_variance_correlation,
        (
            "Correlation Between 32 "
            "Posterior Variance Dimensions"
        ),
        OUTPUT_FOLDER
        / "posterior_variance_correlation.png"
    )

    # -----------------------------------------
    # Analyze active dimensions
    # -----------------------------------------

    (
        latent_mu_variance,
        active_mask,
        active_count
    ) = analyze_active_dimensions(
        mu_all
    )

    # -----------------------------------------
    # Save active dimension results
    # -----------------------------------------

    save_active_dimension_csv(
        latent_mu_variance,
        active_mask
    )

    save_active_dimension_result(
        active_count,
        latent_mu_variance
    )

    save_latent_variance_plot(
        latent_mu_variance
    )

    print()
    print("Finished.")

    print(
        f"Active dimensions: "
        f"{active_count}/{LATENT_DIM}"
    )

    print(
        "All output files are stored in:",
        OUTPUT_FOLDER.resolve()
    )


if __name__ == "__main__":
    main()