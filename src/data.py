from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import kagglehub

def get_loaders (batch_size = 128, img_size = 32, val_frac = 0.1, seed = 42):
    root = Path(kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images"))

    tf = transforms.Compose([
        transforms.Resize((img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    full_train = datasets.ImageFolder(root / "train", transform=tf)
    test_set = datasets.ImageFolder(root / "test", transform=tf)

    n_val = int(len(full_train) * val_frac)
    n_train = len(full_train) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_train, [n_train, n_val], generator=generator)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, val_loader, test_loader, full_train.class_to_idx

if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_loaders()
    print("Classes:", classes)
    print("Train:", len(train_loader.dataset), "Val:", len(val_loader.dataset), "Test:", len(test_loader.dataset))
    images, labels = next(iter(train_loader))
    print("Batch shape:", images.shape, "Labels:", labels[:10])