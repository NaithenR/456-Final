import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import kagglehub
from models import SimpleCNN, build_resnet18
from evaluate import get_predictions, compute_metrics
from corruptions import CORRUPTIONS


class Corrupt:
    def __init__(self, fn, level):
        self.fn = fn
        self.level = level

    def __call__(self, img):
        return self.fn(img, self.level)


def make_test_loader(root, img_size, corruption=None):
    steps = []
    if corruption is not None:
        steps.append(Corrupt(*corruption))  
    steps += [
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ]
    test_set = datasets.ImageFolder(root / "test", transform=transforms.Compose(steps))
    return DataLoader(test_set, batch_size=128, shuffle=False, num_workers=2)


MODELS = {
    "cnn": (SimpleCNN, 32),
    "resnet": (build_resnet18, 224),
}

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images"))

    conditions = [("clean", None)]
    for name, levels in CORRUPTIONS.items():
        for fn, level in levels:
            conditions.append((f"{name}_{level}", (fn, level)))

    results = {}
    for model_name, (builder, img_size) in MODELS.items():
        model = builder().to(device)
        model.load_state_dict(torch.load(f"results/{model_name}_best.pt", map_location=device))
        results[model_name] = {}

        for cond_name, corruption in conditions:
            loader = make_test_loader(root, img_size, corruption)
            labels, probs_fake = get_predictions(model, loader, device)
            metrics, _, _ = compute_metrics(labels, probs_fake)
            results[model_name][cond_name] = metrics
            print(f"{model_name:6s} {cond_name:9s} | acc {metrics['accuracy']:.4f} "
                  f"f1 {metrics['f1']:.4f} auc {metrics['roc_auc']:.4f}")

    with open("results/corruption_eval.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results/corruption_eval.json")