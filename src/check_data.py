from pathlib import Path
import kagglehub

path = kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images")
print("Dataset path:", path)

root = Path(path)
for split in ["train", "test"]:
    for label in ["REAL", "FAKE"]:
        n = len(list((root / split / label).glob("*")))
        print(f"{split}/{label}: {n}")