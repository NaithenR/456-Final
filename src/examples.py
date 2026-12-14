import random
import torch
import matplotlib.pyplot as plt
from PIL import Image
from data import get_loaders
from models import SimpleCNN, build_resnet18
from evaluate import get_predictions, FAKE

MODELS = {
    "cnn": (SimpleCNN, 32, "Custom CNN"),
    "resnet": (build_resnet18, 224, "ResNet-18"),
}
N = 5  # images per row

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for key, (builder, img_size, title) in MODELS.items():
        model = builder().to(device)
        model.load_state_dict(torch.load(f"results/{key}_best.pt", map_location=device))
        _, _, test_loader, _ = get_loaders(batch_size=128, img_size=img_size)

        labels, probs_fake = get_predictions(model, test_loader, device)
        paths = [p for p, _ in test_loader.dataset.samples]
        preds = (probs_fake < 0.5).astype(int)  # 0 = FAKE, 1 = REAL (same as labels)

        order = list(range(len(labels)))
        random.Random(42).shuffle(order)  # mix real and fake, same mix every run

        correct = [i for i in order if preds[i] == labels[i]][:N]
        wrong = [i for i in order if preds[i] != labels[i]][:N]

        fig, axes = plt.subplots(2, N, figsize=(N * 2, 5.5))
        for row, indices in enumerate([correct, wrong]):
            for col, i in enumerate(indices):
                true = "FAKE" if labels[i] == FAKE else "REAL"
                pred = "FAKE" if preds[i] == FAKE else "REAL"
                axes[row, col].imshow(Image.open(paths[i]))
                axes[row, col].set_title(f"true {true}\npred {pred}", fontsize=9)
                axes[row, col].axis("off")

        fig.suptitle(f"{title}: top row correct, bottom row wrong")
        plt.tight_layout()
        plt.subplots_adjust(hspace=0.5, top=0.85)
        plt.savefig(f"results/{key}_examples.png", dpi=150)
        plt.close(fig)
        print(f"Saved results/{key}_examples.png")