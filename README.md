# Plant Disease Detection

A simple image classification app that detects plant diseases using a MobileNetV2-based model.

## Repository Contents

- `app.py` — Flask (or simple) app entrypoint to run inference / serve the model.
- `disease_model.pth` — PyTorch model weights (trained model checkpoint).
- `model.keras` — Keras model file (alternate or exported model).
- `plant-disease-detection-using-mobilenetv2.ipynb` — Notebook with model training and evaluation.
- `plantDisease.ipynb` — Additional notebook for experiments and demos.
- `requirements.txt` — Python dependencies. 

## Requirements

- Python 3.8+ recommended
- Install dependencies:

```bash
pip install -r requirements.txt
```

If you use a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate    # Windows
source venv/bin/activate # macOS / Linux
pip install -r requirements.txt
```

## Running the app

Start the inference/service app (example):

```bash
python app.py
```

After starting, open the displayed URL (commonly `http://127.0.0.1:5000`) and use the web UI or API to upload plant leaf images for prediction.

## Using the models

- `disease_model.pth` is a PyTorch checkpoint. Load it in PyTorch model code that matches the training architecture (MobileNetV2-based).
- `model.keras` is an optional Keras model file — load it with `tensorflow.keras.models.load_model()` if you prefer TF/Keras runtime.

Example PyTorch inference sketch:

```python
import torch
# model = define_your_model()
# model.load_state_dict(torch.load('disease_model.pth', map_location='cpu'))
# model.eval()
```

## Notebooks

- Open `plant-disease-detection-using-mobilenetv2.ipynb` to see training and evaluation steps.
- Use `plantDisease.ipynb` for demos and quick checks.

## Retraining / Fine-tuning

1. Prepare your dataset with folders per class.
2. Use the training notebook or write a training script based on MobileNetV2.
3. Save checkpoints and export to the desired format (`.pth` or Keras `.h5`/`.keras`).

## Tips

- Make sure image preprocessing during inference matches training (resize, normalization, etc.).
- If model file sizes are large, consider storing weights separately (Git LFS) or providing download links.

## License & Contact

Add license information here if applicable. For questions or help, open an issue in this repo or contact the maintainer.

---

Created for the Plant Disease Detection project. Edit this file to add project-specific details, sample screenshots, and model provenance.
