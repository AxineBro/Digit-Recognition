const drawingCanvas = document.getElementById('drawingCanvas');
const dCtx = drawingCanvas.getContext('2d');
let drawing = false;
let hasDrawn = false;

dCtx.strokeStyle = '#00ffcc';
dCtx.lineWidth = 15;
dCtx.lineCap = 'round';
dCtx.shadowColor = '#00ffcc';
dCtx.shadowBlur = 10;

drawingCanvas.addEventListener('mousedown', () => {
    drawing = true;
    hasDrawn = true;
    dCtx.beginPath();
});

drawingCanvas.addEventListener('mouseup', () => {
    drawing = false;
    if (hasDrawn) {
        predict();
    }
});

drawingCanvas.addEventListener('mousemove', (e) => {
    if (!drawing) return;
    const x = e.offsetX;
    const y = e.offsetY;
    dCtx.lineTo(x, y);
    dCtx.stroke();
    dCtx.beginPath();
    dCtx.moveTo(x, y);
});

function clearCanvas() {
    dCtx.fillStyle = 'black';
    dCtx.fillRect(0, 0, drawingCanvas.width, drawingCanvas.height);
    hasDrawn = false;
    resetProbabilities();
    drawNeuralNet([], []);
    document.getElementById('result-display').style.display = 'none';
}

function resetProbabilities() {
    document.querySelectorAll('.prob-item').forEach(item => {
        const fill = item.querySelector('.fill');
        const value = item.querySelector('.prob-value');
        fill.style.width = '0%';
        value.textContent = '0%';
    });
}

function predict() {
    drawingCanvas.toBlob(blob => {
        const formData = new FormData();
        formData.append('image', blob, 'digit.png');

        fetch('/api/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                throw new Error(`Server responded with status ${response.status}`);
            }
            return response.json();
        })
        .then(result => {
            const probabilities = result.probabilities ? Object.values(result.probabilities) : Array(10).fill(0);
            const inputHiddenWeights = result.weights ? result.weights : Array(20).fill(0.1);
            updateProbabilities(probabilities);
            updateResult(probabilities);
            const formattedWeights = [];
            for (let i = 0; i < 4; i++) {
                formattedWeights[i] = [];
                for (let j = 0; j < 6; j++) {
                    formattedWeights[i][j] = inputHiddenWeights[(i * 6 + j) % inputHiddenWeights.length] || 0.1;
                }
            }
            drawNeuralNet(probabilities, formattedWeights);
        })
        .catch(error => {
            console.error('Error:', error);
            alert('Ошибка связи с нейросетью! Проверьте сервер.');
            drawNeuralNet([], []);
        });
    });
}

function updateProbabilities(probs) {
    document.querySelectorAll('.prob-item').forEach((item, index) => {
        const fill = item.querySelector('.fill');
        const value = item.querySelector('.prob-value');
        const prob = (probs[index] * 100).toFixed(0);
        fill.style.width = `${prob}%`;
        value.textContent = `${prob}%`;
    });
}

function updateResult(probs) {
    const maxProb = Math.max(...probs);
    if (maxProb > 0) {
        const maxIndex = probs.indexOf(maxProb);
        document.getElementById('max-digit').textContent = maxIndex;
        document.getElementById('max-prob').textContent = (maxProb * 100).toFixed(0);
        document.getElementById('result-display').style.display = 'block';
    } else {
        document.getElementById('result-display').style.display = 'none';
    }
}

const neuralCanvas = document.getElementById('neuralCanvas');
const nCtx = neuralCanvas.getContext('2d');

function drawNeuralNet(probs, inputHiddenWeights) {
    nCtx.clearRect(0, 0, neuralCanvas.width, neuralCanvas.height);

    const layers = [
        { neurons: 4, x: 50 },
        { neurons: 6, x: 250 },
        { neurons: 10, x: 450 }
    ];

    // Рисуем нейроны
    layers.forEach(layer => {
        const spacing = neuralCanvas.height / (layer.neurons + 1);
        for (let i = 0; i < layer.neurons; i++) {
            nCtx.beginPath();
            nCtx.arc(layer.x, (i + 1) * spacing, 20, 0, 2 * Math.PI);
            nCtx.fillStyle = '#333';
            nCtx.fill();
            nCtx.strokeStyle = '#00ffcc';
            nCtx.lineWidth = 2;
            nCtx.shadowColor = '#00ffcc';
            nCtx.shadowBlur = 15;
            nCtx.stroke();
        }
    });

    for (let l = 0; l < layers.length - 1; l++) {
        const current = layers[l];
        const next = layers[l + 1];
        const currentSpacing = neuralCanvas.height / (current.neurons + 1);
        const nextSpacing = neuralCanvas.height / (next.neurons + 1);

        for (let i = 0; i < current.neurons; i++) {
            for (let j = 0; j < next.neurons; j++) {
                nCtx.beginPath();
                nCtx.moveTo(current.x + 20, (i + 1) * currentSpacing);
                nCtx.lineTo(next.x - 20, (j + 1) * nextSpacing);
                let alpha, width, blur;
                if (l === 0) {
                    alpha = (inputHiddenWeights && inputHiddenWeights[i] && inputHiddenWeights[i][j]) || 0.1;
                    width = 1 + (alpha * 5);
                    blur = 10 + (alpha * 20);
                } else {
                    alpha = (probs && probs[j]) || 0.1;
                    width = 1 + (alpha * 5);
                    blur = 10 + (alpha * 20);
                }
                nCtx.strokeStyle = `rgba(0, 255, 204, ${alpha})`;
                nCtx.lineWidth = width;
                nCtx.shadowBlur = blur;
                nCtx.stroke();
            }
        }
    }
}

clearCanvas();
drawNeuralNet([], []);