# How to Explain This Project (Viva & Presentation Guide)

This guide walks through every part of the Handwritten Digit Recognizer so you can explain **what it does**, **why each design choice was made**, and **which `IriXsi/LAB_works_AIML302` lab each technique comes from**.

---

## 1. Big Picture (30-Second Summary)

- **Goal:** Classify `28x28` grayscale handwritten digits (`0`–`9`) from MNIST using a PyTorch **Multi-Layer Perceptron (MLP)**, compare **4 activation functions** (`ReLU`, `LeakyReLU`, `Tanh`, `Sigmoid`) under identical training conditions, and deploy an interactive **Flask + HTML5 Canvas** web app where anyone can draw a digit and inspect live predictions.
- **Pipeline:**
  1. **Data (`src/data.py`):** Download MNIST, scale pixels `0..255` -> `0.0..1.0`, split 60,000 training images into **50,000 train + 10,000 validation**, and keep **10,000 test** images untouched for final reporting.
  2. **Model (`src/models.py`):** Configurable `DigitMLP` built with `nn.Flatten()` -> `N` hidden blocks (`Linear -> BatchNorm1d -> Activation -> Dropout`) -> `Linear(width, 10)`.
  3. **Training & Selection (`src/train.py`):** 5-step PyTorch loop (`zero_grad`, forward, `CrossEntropyLoss`, `backward`, `step`) using `Adam`, saving the checkpoint only when validation accuracy improves (`best_model.pt`), then reloading best weights before testing.
  4. **Error Analysis (`src/evaluate.py`):** Softmax probabilities, per-digit accuracy (`0`–`9`), 10x10 confusion matrix, and top confused digit pairs.
  5. **Deployment (`app.py`, `src/inference.py`):** HTML5 drawing pad -> MNIST-style bounding-box crop & center-of-mass alignment -> live prediction & comparison across all 4 activation models.

---

## 2. Exact Mapping to `IriXsi/LAB_works_AIML302` Labs

| Technique in Our Project | Where It Lives | AIML302 Lab Reference |
|---|---|---|
| Activation functions (`Sigmoid`, `Tanh`, `ReLU`, `LeakyReLU`) & non-linear decision boundaries | `src/models.py`, `src/train.py` | **Lab 2** (`LAB2_Ibrokhimkhuja_R_A85205223012.ipynb`) |
| Multi-layer hidden representations & gradient flow during backpropagation | `src/models.py`, `src/train.py` | **Lab 3** (`Lab3_A85205223012.ipynb`) |
| Reproducible seeds (`torch.manual_seed`), `cuda`/`cpu` device selection, `unsqueeze` | `src/config.py`, `src/data.py`, `src/inference.py` | **Lab 4** (`Lab4_A85205223012.ipynb`) |
| MNIST `0..1` scaling, 50k/10k/10k split, `DataLoader(batch_size=64)`, `nn.Flatten()`, `CrossEntropyLoss`, 5-step loop, `evaluate()`, `plot_history`, `plot_comparison` | `src/data.py`, `src/train.py`, `src/evaluate.py` | **Lab 5** (`Lab5_A85205223012.ipynb`) |
| `build_model` factory (depth, width, `BatchNorm1d`, `Dropout`), `set_seed`, `count_parameters`, checkpointing (`torch.save` / `load_state_dict`) on best val accuracy | `src/config.py`, `src/models.py`, `src/train.py` | **Lab 6** (`Lab6_A85205223012.ipynb`) |
| `torch.softmax(logits, dim=1)`, per-class accuracy, confusion matrix heatmap, top confused pairs | `src/evaluate.py`, `src/inference.py` | **Lab 8** (`Lab8_A85205223012.ipynb`) |
| Input alignment / preprocessing consistency for real drawn digits | `src/data.py` (`preprocess_drawn_image`) | **Lab 9** (`Lab9_A85205223012.ipynb`) |

---

## 3. Key Questions an Examiner/Professor Might Ask

### Q1: Why can't a single-layer perceptron solve MNIST accurately?
- From **Lab 2**, a single-layer perceptron computes $z = W x + b$ and can only learn **linear decision boundaries**. Just as a single perceptron fails on XOR, raw pixel classification has complex non-linear class boundaries (e.g., curved loops in `8`, `3`, `5`). Stacking hidden `Linear` layers with non-linear activations (**Lab 3**) lets the MLP bend space into curved regions.

### Q2: Why compare `ReLU`, `LeakyReLU`, `Tanh`, and `Sigmoid`?
- **Sigmoid** $\sigma(z) = \frac{1}{1+e^{-z}}$ squashes values into $(0, 1)$, so its maximum derivative is $0.25$ and saturates near $0$ for large $|z|$ — causing **vanishing gradients** in deeper layers.
- **Tanh** centers outputs in $(-1, 1)$ (zero-centered, better than Sigmoid), though it still saturates at large $|z|$.
- **ReLU** $\max(0, z)$ keeps gradient $= 1$ for $z > 0$, avoiding saturation and converging much faster, though neurons stuck at $z < 0$ have zero gradient ("dying ReLU").
- **LeakyReLU** $\max(0.01 z, z)$ keeps a small positive slope $0.01$ for negative $z$, preventing dead neurons while retaining ReLU's speed.
- Note: Because our MLP includes **BatchNorm1d** (**Lab 6**), even Sigmoid and Tanh train much better than without BatchNorm because BatchNorm keeps pre-activations centered near zero (out of the flat saturation tails!).

### Q3: Why do we use `nn.CrossEntropyLoss` without a `Softmax` layer at the end of `DigitMLP`?
- From **Lab 5**, PyTorch's `nn.CrossEntropyLoss` internally combines `LogSoftmax + NLLLoss` for numerical stability. So the model outputs **raw logits** during training, and during evaluation/deployment (**Lab 8**) we apply `torch.softmax(logits, dim=1)` to display clean `0%–100%` probabilities.

### Q4: Why do we save checkpoints using validation accuracy instead of test accuracy?
- From **Lab 5 & Lab 6**, the **test set must remain unseen** during model selection and hyperparameter choices. We tune/select the best epoch and best activation using `val_acc`, reload the saved `state_dict`, and evaluate `test_acc` once at the end as an unbiased estimate.

### Q5: Why does `preprocess_drawn_image()` crop and center-of-mass align the user's canvas stroke?
- An MLP flattens `(28, 28)` into `784` fixed pixel positions (`nn.Flatten()`). Unlike a CNN (**Lab 7/8**), an MLP is **not translation-invariant**: if a user draws a small `7` in the corner of the canvas, the `784` pixel coordinates will not line up with MNIST training digits (which are fitted into a 20x20 box centered at `(14, 14)`). Cropping to the bounding box, resizing to 20px, and shifting by center-of-mass puts the user's stroke right where the MLP expects it.
