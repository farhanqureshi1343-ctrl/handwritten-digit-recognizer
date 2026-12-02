"""Unit tests for canvas-to-MNIST preprocessing and DataLoader helpers."""

from PIL import Image, ImageDraw
import torch

from src.data import make_loader, preprocess_drawn_image


def test_blank_canvas_is_detected() -> None:
    # Ensure an empty black image is flagged as blank with an all-zero tensor.
    blank = Image.new("L", (280, 280), color=0)
    tensor, preview, is_blank = preprocess_drawn_image(blank)
    assert is_blank is True
    assert tensor.shape == (1, 28, 28)
    assert float(tensor.max()) == 0.0
    assert preview.shape == (28, 28)


def test_off_center_digit_is_centered_and_normalized() -> None:
    # Draw a stroke in the corner and check it moves to the middle (10..17).
    img = Image.new("L", (280, 280), color=0)
    draw = ImageDraw.Draw(img)
    # Draw a bright vertical stroke in the top-left corner (far off-center)
    draw.line([(30, 20), (30, 90)], fill=255, width=16)

    tensor, preview, is_blank = preprocess_drawn_image(img)
    assert is_blank is False
    assert tensor.shape == (1, 28, 28)
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    assert float(tensor.max()) == 1.0

    # Center of mass should now be close to the middle (index ~13.5)
    grid = tensor.squeeze(0)
    ys, xs = torch.meshgrid(torch.arange(28), torch.arange(28), indexing="ij")
    cy = float((ys * grid).sum() / grid.sum())
    cx = float((xs * grid).sum() / grid.sum())
    assert 10.0 <= cy <= 17.0
    assert 10.0 <= cx <= 17.0
    assert preview.dtype.name == "uint8"


def test_light_background_is_inverted_automatically() -> None:
    # Verify dark ink on a white background flips to white ink on black (0.0 corners).
    img = Image.new("L", (140, 140), color=255)
    draw = ImageDraw.Draw(img)
    draw.ellipse([(40, 30), (100, 110)], outline=0, width=10)

    tensor, _, is_blank = preprocess_drawn_image(img)
    assert is_blank is False
    # Background corners must be 0.0 after inversion
    assert float(tensor[0, 0, 0]) == 0.0
    assert float(tensor.max()) == 1.0


def test_make_loader_batch_shapes() -> None:
    # Check that DataLoader yields batches of the expected (32, 28, 28) shape.
    x = torch.rand(100, 28, 28)
    y = torch.randint(0, 10, (100,))
    loader = make_loader(x, y, batch_size=32, shuffle=False)
    xb, yb = next(iter(loader))
    assert xb.shape == (32, 28, 28)
    assert yb.shape == (32,)
