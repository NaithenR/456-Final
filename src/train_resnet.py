import json
import torch
import torch.nn as nn
from data import get_loaders
from models import build_resnet18
from train_cnn import train_one_epoch, validate

EPOCHS = 5
LR = 0.0001
SEED = 42

if __name__ == "__main__":
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    train_loader, val_loader, _, _ = get_loaders(batch_size=64, img_size=224)
    model = build_resnet18().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, loss_fn, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch:2d} | train loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "results/resnet_best.pt")
            print(" ->Saved best model")

    with open("results/resnet_history.json", "w") as f:
        json.dump(history, f)

    print("Best val acc:", best_val_acc)