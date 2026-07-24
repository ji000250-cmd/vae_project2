from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGE_FOLDER = Path("images")
IMAGE_SIZE = 128
LATENT_DIM = 32
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


class ImageFolderDataset(Dataset):
    def __init__(self, folder):
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        self.image_paths = [
            path
            for path in folder.rglob("*")
            if path.suffix.lower() in extensions
        ]

        if len(self.image_paths) == 0:
            raise RuntimeError("There's no images.")

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        return image


dataset = ImageFolderDataset(IMAGE_FOLDER)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

analysis_loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Number of images:", len(dataset))


class VAE(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(256 * 8 * 8, latent_dim)
        self.fc_logvar = nn.Linear(256 * 8 * 8, latent_dim)

        self.decoder_input = nn.Linear(
            latent_dim,
            256 * 8 * 8
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid()
        )

    def encode(self, x):
        hidden = self.encoder(x)
        hidden = hidden.view(hidden.size(0), -1)

        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)

        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)

        return mu + epsilon * std

    def decode(self, z):
        hidden = self.decoder_input(z)
        hidden = hidden.view(-1, 256, 8, 8)

        return self.decoder(hidden)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decode(z)

        return reconstructed, mu, logvar


model = VAE(LATENT_DIM).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


def vae_loss(reconstructed, original, mu, logvar):
    reconstruction_loss = F.mse_loss(
        reconstructed,
        original,
        reduction="sum"
    )

    kl_loss = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return reconstruction_loss + kl_loss


def train():
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0

        for images in loader:
            images = images.to(device)

            optimizer.zero_grad()

            reconstructed, mu, logvar = model(images)

            loss = vae_loss(
                reconstructed,
                images,
                mu,
                logvar
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(dataset)

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"loss: {average_loss:.4f}"
        )

    torch.save(model.state_dict(), "vae_32d.pth")
    print("Model saved: vae_32d.pth")


def collect_latent_values():
    model.eval()

    mu_list = []
    variance_list = []

    with torch.no_grad():
        for images in analysis_loader:
            images = images.to(device)

            mu, logvar = model.encode(images)
            variance = torch.exp(logvar)

            mu_list.append(mu.cpu())
            variance_list.append(variance.cpu())

    mu_all = torch.cat(mu_list, dim=0).numpy()
    variance_all = torch.cat(
        variance_list,
        dim=0
    ).numpy()

    print("mu shape:", mu_all.shape)
    print("variance shape:", variance_all.shape)

    return mu_all, variance_all


def save_heatmap(matrix, title, filename):
    plt.figure(figsize=(10, 8))

    plt.imshow(
        matrix,
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="Pearson correlation")
    plt.xlabel("Latent dimension")
    plt.ylabel("Latent dimension")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

    print("Saved:", filename)


train()

mu_all, variance_all = collect_latent_values()

mu_correlation = np.corrcoef(
    mu_all,
    rowvar=False
)

variance_correlation = np.corrcoef(
    variance_all,
    rowvar=False
)

np.savetxt(
    "mu_values.csv",
    mu_all,
    delimiter=","
)

np.savetxt(
    "variance_values.csv",
    variance_all,
    delimiter=","
)

np.savetxt(
    "mu_correlation.csv",
    mu_correlation,
    delimiter=","
)

np.savetxt(
    "variance_correlation.csv",
    variance_correlation,
    delimiter=","
)

save_heatmap(
    mu_correlation,
    "Correlation Between 32 Mu Dimensions",
    "mu_correlation.png"
)

save_heatmap(
    variance_correlation,
    "Correlation Between 32 Variance Dimensions",
    "variance_correlation.png"
)

print("Finished.")