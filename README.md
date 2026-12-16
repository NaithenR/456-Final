# CIFAKE: Real vs AI-Generated Image Detection

CECS 456 — Project 1

## 1. Install dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 2. Get the data
The CIFAKE dataset downloads automatically through `kagglehub` the first time a script runs. No API key is needed.

Source: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images

## 3. Train
```bash
python src/train_cnn.py
python src/train_resnet.py
```

## 4. Evaluate
```bash
python src/evaluate.py
python src/corruption_eval.py
```

Run all commands from the project root. Results are saved to `results/`

## Credits
- Dataset: CIFAKE (Bird & Lotfi, 2024) — https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
- Pretrained model: ResNet-18 with ImageNet weights from torchvision (He et al., 2016)
