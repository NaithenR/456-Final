import io
from pathlib import Path
from PIL import Image, ImageFilter
import matplotlib.pyplot as plt
import kagglehub

def jpeg(img,quality):
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return Image.open(buf).convert('RGB')

def blur(img,radius):
    return img.filter(ImageFilter.GaussianBlur(radius))

CORRUPTIONS = {
    "jpeg": [(jpeg, 90), (jpeg, 50), (jpeg, 10)],
    "blur": [(blur, 0.5), (blur, 1.0), (blur, 1.5)],
}

if __name__ == "__main__":
    root = Path(kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images"))
    paths = sorted((root / "test" / "REAL").glob("*"))[:2] + sorted((root / "test" / "FAKE").glob("*"))[:2]

    columns = [("clean", None, None)]
    for name, levels in CORRUPTIONS.items():
        for fn, level in levels:
            columns.append((f"{name} {level}", fn, level))

    fig, axes = plt.subplots(len(paths), len(columns), figsize=(len(columns) * 1.5, len(paths) * 1.6))
    for r, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        for c, (label, fn, level) in enumerate(columns):
            out = img if fn is None else fn(img, level)
            axes[r, c].imshow(out)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(label, fontsize=8)
        axes[r, 0].text(-8, 16, p.parent.name, rotation=90, va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig("results/corruption_examples.png", dpi=150, bbox_inches="tight")
    print("Saved results/corruption_examples.png")