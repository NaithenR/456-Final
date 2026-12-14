import json
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from data import get_loaders
from models import SimpleCNN, build_resnet18

FAKE = 0


def get_predictions(model, loader, device):
    model.eval()
    all_labels, all_probs_fake = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            probs = torch.softmax(outputs, dim=1)
            all_probs_fake.append(probs[:, FAKE].cpu())
            all_labels.append(labels)
    labels = torch.cat(all_labels).numpy()
    probs_fake = torch.cat(all_probs_fake).numpy()
    return labels, probs_fake


def compute_metrics(labels, probs_fake):
    y_true = (labels == FAKE).astype(int)   
    y_pred = (probs_fake >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, probs_fake),
    }, y_true, y_pred


def run_evaluation(model, img_size, name, title, device):
    _, _, test_loader, _ = get_loaders(batch_size=128, img_size=img_size)
    labels, probs_fake = get_predictions(model, test_loader, device)
    metrics, y_true, y_pred = compute_metrics(labels, probs_fake)
    print(title, metrics)

    with open(f"results/{name}_test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["REAL", "FAKE"]).plot(cmap="Blues")
    plt.title(f"{title} - Clean Test Set")
    plt.savefig(f"results/{name}_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cnn = SimpleCNN().to(device)
    cnn.load_state_dict(torch.load("results/cnn_best.pt", map_location=device))
    run_evaluation(cnn, 32, "cnn", "Custom CNN", device)

    resnet = build_resnet18().to(device)
    resnet.load_state_dict(torch.load("results/resnet_best.pt", map_location=device))
    run_evaluation(resnet, 224, "resnet", "ResNet-18", device)