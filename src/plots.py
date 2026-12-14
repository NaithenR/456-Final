import json
import matplotlib.pyplot as plt

# Learning curves
with open("results/cnn_history.json") as f:
    cnn = json.load(f)
with open("results/resnet_history.json") as f:
    resnet = json.load(f)

cnn_epochs = range(1, len(cnn["train_loss"]) + 1)
resnet_epochs = range(1, len(resnet["train_loss"]) + 1)

plt.figure(figsize=(11, 4))

plt.subplot(1, 2, 1)
plt.plot(cnn_epochs, cnn["train_loss"], "b--", label="CNN train")
plt.plot(cnn_epochs, cnn["val_loss"], "b-", label="CNN val")
plt.plot(resnet_epochs, resnet["train_loss"], "r--", label="ResNet train")
plt.plot(resnet_epochs, resnet["val_loss"], "r-", label="ResNet val")
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(cnn_epochs, cnn["train_acc"], "b--", label="CNN train")
plt.plot(cnn_epochs, cnn["val_acc"], "b-", label="CNN val")
plt.plot(resnet_epochs, resnet["train_acc"], "r--", label="ResNet train")
plt.plot(resnet_epochs, resnet["val_acc"], "r-", label="ResNet val")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("results/learning_curves.png", dpi=150)
plt.close()
print("Saved results/learning_curves.png")

#Accuracy under corruption
with open("results/corruption_eval.json") as f:
    results = json.load(f)

jpeg_tests = ["clean", "jpeg_90", "jpeg_50", "jpeg_10"]
blur_tests = ["clean", "blur_0.5", "blur_1.0", "blur_1.5"]

plt.figure(figsize=(11, 4))

plt.subplot(1, 2, 1)
plt.plot(jpeg_tests, [results["cnn"][t]["accuracy"] for t in jpeg_tests], "bo-", label="Custom CNN")
plt.plot(jpeg_tests, [results["resnet"][t]["accuracy"] for t in jpeg_tests], "ro-", label="ResNet-18")
plt.axhline(0.5, color="gray", linestyle=":", label="Chance")
plt.title("JPEG compression")
plt.ylabel("Test accuracy")
plt.ylim(0.4, 1.0)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(blur_tests, [results["cnn"][t]["accuracy"] for t in blur_tests], "bo-", label="Custom CNN")
plt.plot(blur_tests, [results["resnet"][t]["accuracy"] for t in blur_tests], "ro-", label="ResNet-18")
plt.axhline(0.5, color="gray", linestyle=":", label="Chance")
plt.title("Gaussian blur")
plt.ylim(0.4, 1.0)
plt.legend()

plt.tight_layout()
plt.savefig("results/corruption_accuracy.png", dpi=150)
plt.close()
print("Saved results/corruption_accuracy.png")