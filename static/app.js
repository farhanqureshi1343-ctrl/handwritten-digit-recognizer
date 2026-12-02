// Grab the HTML elements for the drawing canvas, buttons, and prediction results.
const canvas = document.getElementById("drawCanvas");
const ctx = canvas.getContext("2d");
const brushSlider = document.getElementById("brushSize");
const livePredictCheckbox = document.getElementById("livePredict");
const activationSelect = document.getElementById("activationSelect");
const predictBtn = document.getElementById("predictBtn");
const clearBtn = document.getElementById("clearBtn");

const predictedDigitEl = document.getElementById("predictedDigit");
const confidenceTextEl = document.getElementById("confidenceText");
const mnistPreviewEl = document.getElementById("mnistPreview");
const probBarsEl = document.getElementById("probBars");
const allModelsEl = document.getElementById("allModelsCompare");

let isDrawing = false;
let lastPoint = null;
let liveTimer = null;

function initCanvas() {
  // Fill the pad black and set white rounded ink to match MNIST digits.
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#ffffff";
  renderProbabilityBars(new Array(10).fill(0), null);
}

function getPointerPos(event) {
  // Convert screen mouse/touch coordinates into exact 280x280 canvas pixels.
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
  };
}

function startDraw(event) {
  // Start drawing when the user presses down and paint an initial dot.
  isDrawing = true;
  lastPoint = getPointerPos(event);
  ctx.lineWidth = Number(brushSlider.value);
  ctx.beginPath();
  ctx.arc(lastPoint.x, lastPoint.y, ctx.lineWidth / 2, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
}

function moveDraw(event) {
  // Draw a smooth line from the previous point to the current pointer position.
  if (!isDrawing) return;
  const pos = getPointerPos(event);
  ctx.lineWidth = Number(brushSlider.value);
  ctx.beginPath();
  ctx.moveTo(lastPoint.x, lastPoint.y);
  ctx.lineTo(pos.x, pos.y);
  ctx.stroke();
  lastPoint = pos;

  if (livePredictCheckbox.checked) {
    scheduleLivePredict();
  }
}

function stopDraw() {
  // End the stroke and immediately predict if Live Predict is turned on.
  if (!isDrawing) return;
  isDrawing = false;
  lastPoint = null;
  if (livePredictCheckbox.checked) {
    predictDigit();
  }
}

function scheduleLivePredict() {
  // Wait 140ms after movement pauses so we don't spam the server every pixel.
  if (liveTimer) clearTimeout(liveTimer);
  liveTimer = setTimeout(predictDigit, 140);
}

function renderProbabilityBars(probs, topDigit) {
  // Draw 10 horizontal bars (0 to 9) and highlight the highest-scoring digit.
  probBarsEl.innerHTML = "";
  probs.forEach((prob, digit) => {
    const pct = (prob * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = "prob-row";

    const digitLabel = document.createElement("span");
    digitLabel.textContent = digit;

    const track = document.createElement("div");
    track.className = "prob-track";

    const fill = document.createElement("div");
    fill.className = "prob-fill" + (digit === topDigit ? " top" : "");
    fill.style.width = `${Math.max(0, Math.min(100, prob * 100))}%`;
    track.appendChild(fill);

    const pctLabel = document.createElement("span");
    pctLabel.textContent = `${pct}%`;

    row.appendChild(digitLabel);
    row.appendChild(track);
    row.appendChild(pctLabel);
    probBarsEl.appendChild(row);
  });
}

async function predictDigit() {
  // Export canvas as a PNG string and send it to Flask /predict.
  const dataUrl = canvas.toDataURL("image/png");
  const activation = activationSelect ? activationSelect.value : null;

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl, activation }),
    });
    const data = await response.json();

    if (!response.ok) {
      confidenceTextEl.textContent = data.error || "Prediction failed";
      return;
    }

    // Show the centered 28x28 preview image that was fed into the MLP.
    if (data.preview_data_url) {
      mnistPreviewEl.src = data.preview_data_url;
    }

    if (data.is_blank) {
      predictedDigitEl.textContent = "–";
      confidenceTextEl.textContent = "Canvas is blank";
      renderProbabilityBars(new Array(10).fill(0), null);
      allModelsEl.innerHTML =
        '<span class="muted">Draw a digit to compare ReLU, LeakyReLU, Tanh, and Sigmoid live.</span>';
      return;
    }

    // Display the guessed digit, confidence %, and 10 probability bars.
    predictedDigitEl.textContent = String(data.predicted_digit);
    confidenceTextEl.textContent = `${data.activation_label}: ${(data.confidence * 100).toFixed(1)}% confidence`;
    renderProbabilityBars(data.probabilities, data.predicted_digit);

    // Render mini cards comparing ReLU, LeakyReLU, Tanh, and Sigmoid side by side.
    if (Array.isArray(data.all_models) && data.all_models.length > 0) {
      allModelsEl.innerHTML = "";
      data.all_models.forEach((m) => {
        const card = document.createElement("div");
        card.className = "mini-card";
        card.innerHTML = `
          <div>${m.label}</div>
          <div class="mini-digit">${m.predicted_digit} <span class="muted">(${(m.confidence * 100).toFixed(1)}%)</span></div>
        `;
        allModelsEl.appendChild(card);
      });
    }
  } catch (err) {
    confidenceTextEl.textContent = `Request error: ${err.message}`;
  }
}

function clearCanvas() {
  // Reset the black drawing pad and clear all previous prediction text.
  initCanvas();
  predictedDigitEl.textContent = "–";
  confidenceTextEl.textContent = "Draw a digit to start";
  mnistPreviewEl.removeAttribute("src");
  allModelsEl.innerHTML =
    '<span class="muted">Draw a digit to compare ReLU, LeakyReLU, Tanh, and Sigmoid live.</span>';
}

// Connect mouse/touch drawing events, buttons, and model dropdown changes.
canvas.addEventListener("pointerdown", startDraw);
canvas.addEventListener("pointermove", moveDraw);
window.addEventListener("pointerup", stopDraw);
clearBtn.addEventListener("click", clearCanvas);
predictBtn.addEventListener("click", predictDigit);
if (activationSelect) {
  activationSelect.addEventListener("change", predictDigit);
}

// Initialize a blank canvas as soon as the page loads.
initCanvas();
