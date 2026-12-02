# Handwritten Digit Recognizer (PyTorch MLP on MNIST)

An end-to-end deep learning experiment and interactive web application that trains **Multi-Layer Perceptrons (MLPs)** in **PyTorch** on **MNIST**, compares **4 activation functions** (`ReLU`, `LeakyReLU`, `Tanh`, `Sigmoid`), analyzes errors per digit, and deploys a **Flask + HTML5 Canvas** drawing app for real-time inference.

Built using techniques studied from [**IriXsi/LAB_works_AIML302**](https://github.com/IriXsi/LAB_works_AIML302), with inline comments inside every Python module citing the exact lab notebooks.

---

## Measured Experiment Results (MNIST, 10 Epochs, Seed 42)

Shared architecture (`Lab 6` pattern): `Flatten(784) -> 3x [Linear(256) -> BatchNorm1d -> Activation -> Dropout(0.2)] -> Linear(10)` (`336,650` trainable parameters), trained with `Adam(lr=0.001)` and `CrossEntropyLoss` on 50,000 train / 10,000 validation / 10,000 test images.

| Activation | Best Epoch | Best Val Acc | Test Acc | Test Loss | Train–Val Gap |
|---|---:|---:|---:|---:|---:|
| **ReLU** | 10 | **98.32%** | **98.21%** | **0.0577** | -0.07% |
| **LeakyReLU (0.01)** | 10 | 98.24% | 98.17% | 0.0612 | 0.01% |
| **Tanh** | 8 | 97.65% | 97.57% | 0.0777 | 0.05% |
| **Sigmoid** | 10 | 97.54% | 97.37% | 0.0851 | -1.14% |

Top confused digit pairs on the 10,000-image test set (`Lab 8` analysis): `5 -> 3` (11), `7 -> 2` (10), `4 -> 9` (10), `9 -> 7` (9), `9 -> 4` (7).

---

## AIML302 Lab Technique Mapping

- **Lab 2** (`LAB2_Ibrokhimkhuja_R_A85205223012.ipynb`): Activation functions (`Sigmoid`, `Tanh`, `ReLU`, `LeakyReLU`) & non-linear decision boundaries.
- **Lab 3** (`Lab3_A85205223012.ipynb`): Multi-layer perceptron structure & backpropagation gradient flow.
- **Lab 4** (`Lab4_A85205223012.ipynb`): Reproducibility (`torch.manual_seed`), `cuda`/`cpu` device selection, `unsqueeze`.
- **Lab 5** (`Lab5_A85205223012.ipynb`): MNIST `0..1` normalization, 50k/10k/10k split, `DataLoader(batch_size=64)`, `nn.Flatten`, `CrossEntropyLoss`, 5-step training loop, learning-curve plots.
- **Lab 6** (`Lab6_A85205223012.ipynb`): `build_mlp_model` factory (depth, width, `BatchNorm1d`, `Dropout`), `count_parameters`, validation-accuracy checkpointing (`torch.save` / `load_state_dict`).
- **Lab 8** (`Lab8_A85205223012.ipynb`): `torch.softmax` class probabilities, per-class accuracy, confusion matrix, top confused pairs.
- **Lab 9** (`Lab9_A85205223012.ipynb`): Consistent input preprocessing (`preprocess_drawn_image` crops & center-of-mass aligns user canvas strokes into MNIST 28x28 format).

See [EXPLANATION.md](EXPLANATION.md) for a complete viva/presentation walkthrough.

---

## Quick Start & Commands

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run the automated test suite
pytest -v

# 3. (Optional) Re-run training & activation comparison from scratch
python run_experiment.py

# 4. Launch the interactive Digit Recognizer web app
python app.py
```

Then open **http://127.0.0.1:5000** in your browser, draw any digit (`0`–`9`), inspect the 28x28 preprocessed input, and compare `ReLU`, `LeakyReLU`, `Tanh`, and `Sigmoid` live!
