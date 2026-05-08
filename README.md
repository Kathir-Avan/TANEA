# TANEA — Temporal Adaptive Neural Evolutionary Algorithm
### Physiological Abnormality Predictor · Production-Style ML Project

---

## 🧠 What Is TANEA?

TANEA is a hybrid deep learning system that predicts physiological abnormalities
from time-series vital signs using three combined techniques:

| Component | What it does |
|---|---|
| **Bidirectional LSTM** | Learns temporal patterns in vital sign sequences |
| **Temporal Self-Attention** | Weights important time steps higher for classification |
| **Genetic Algorithm (DEAP)** | Evolves optimal hyperparameters (hidden size, LR, dropout…) |
| **Time-Decay Loss** | Gives recent data higher importance during training |
| **Sliding Window Adaptation** | Continuously retrains on incoming data streams |

**Input** → sequences of: Heart Rate, SpO₂, Body Temperature, Respiration Rate, Systolic BP  
**Output** → Normal / Fever / Hypoxia / Cardiac Anomaly / Hypotension

---

## 📁 Project Structure

```
tanea/
├── data/                      # Generated datasets (CSV)
├── models/                    # Saved model checkpoints + scaler
├── results/                   # Plots (loss curves, confusion matrix, etc.)
├── logs/                      # Optional log files
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Synthetic data generation + preprocessing
│   ├── model.py               # LSTM + Attention architecture + ModelConfig
│   ├── evolutionary.py        # DEAP Genetic Algorithm optimizer
│   ├── train.py               # Training loop + sliding-window adaptation
│   └── evaluate.py            # Metrics, confusion matrix, visualisations
├── run.py                     # 🚀 Main entry point
├── api.py                     # FastAPI REST endpoint
└── requirements.txt
```

---

## ⚙️ Setup — Windows / macOS / Linux

### Step 1 — Prerequisites
- Python 3.10 or higher
- pip

### Step 2 — Create virtual environment

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

> If you have a CUDA GPU, replace `torch` in requirements.txt with:
> `torch==2.1.0+cu118` and install from https://pytorch.org

---

## 🚀 Running the Pipeline

### Option A — Quick run (skip EA, default config)
```bash
python run.py --skip-ea --epochs 30
```

### Option B — Full pipeline with Genetic Algorithm
```bash
python run.py --ea-pop 10 --ea-gen 5 --ea-epochs 5 --epochs 40
```

### Option C — Binary classification
```bash
python run.py --task binary --skip-ea --epochs 25
```

### Option D — With sliding-window temporal adaptation
```bash
python run.py --skip-ea --epochs 30 --sliding
```

### All CLI flags
| Flag | Default | Description |
|---|---|---|
| `--task` | multiclass | `binary` or `multiclass` |
| `--samples` | 2000 | Number of synthetic patients |
| `--timesteps` | 50 | Time steps per sequence |
| `--epochs` | 30 | Training epochs |
| `--ea-pop` | 8 | EA population size |
| `--ea-gen` | 5 | EA generations |
| `--ea-epochs` | 5 | Quick-train epochs per fitness call |
| `--skip-ea` | False | Skip EA, use default config |
| `--sliding` | False | Run sliding-window adaptation |
| `--device` | cpu | `cpu` or `cuda` |

---

## 🌐 REST API

After training, start the API:
```bash
python api.py
# or
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### Endpoints

#### `GET /health`
```json
{"status": "ok", "model_loaded": true}
```

#### `GET /classes`
```json
{"classes": {"0": "Normal", "1": "Fever", "2": "Hypoxia", ...}}
```

#### `POST /predict`
**Request:**
```json
{
  "vitals": [
    {"heart_rate": 110, "spo2": 91, "body_temp": 37.0, "resp_rate": 26, "systolic_bp": 115},
    {"heart_rate": 118, "spo2": 89, "body_temp": 37.1, "resp_rate": 28, "systolic_bp": 112}
  ]
}
```

**Response:**
```json
{
  "predicted_class": "Hypoxia",
  "binary_label": "Abnormal",
  "confidence": 0.9987,
  "class_probabilities": {
    "Normal": 0.0001,
    "Fever": 0.0003,
    "Hypoxia": 0.9987,
    "Cardiac_Anomaly": 0.0005,
    "Hypotension": 0.0004
  },
  "is_abnormal": true
}
```

**cURL example:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"vitals":[{"heart_rate":95,"spo2":92,"body_temp":38.9,"resp_rate":25,"systolic_bp":118}]}'
```

---

## 📊 Output Files

| File | Description |
|---|---|
| `results/training_history.png` | Train/Val loss and accuracy curves |
| `results/confusion_matrix.png` | Confusion matrix (counts + normalised) |
| `results/prediction_results.png` | Per-sample signal + prediction overlay |
| `results/ea_convergence.png` | GA fitness convergence across generations |
| `results/sliding_window.png` | Accuracy per sliding window |
| `models/best_model.pt` | Saved PyTorch model weights |
| `models/scaler.pkl` | Fitted StandardScaler for inference |

---

## 🔬 Algorithm Details

### Genetic Algorithm Encoding
Each **individual** in the population is a float vector:
```
[hidden_size, num_layers, dropout, learning_rate, batch_size]
```

**Operators:**
- **Crossover:** Simulated Binary Crossover (SBX, η=20)
- **Mutation:** Polynomial mutation (η=20, indpb=0.3)
- **Selection:** Tournament selection (k=3)
- **Fitness:** Validation F1-macro after N gradient descent epochs

### Temporal Decay Loss
```
weight_i = decay_factor ^ ((N - i) / N)
loss = mean(weight_i * CrossEntropy(logit_i, y_i))
```
Samples at index `N-1` (newest) have weight `1.0`.
Samples at index `0` (oldest) have weight `decay_factor`.

### Sliding Window Retraining
```
for window [start : start+W]:
    retrain model for K epochs on this window
    evaluate on held-out validation set
```
Simulates a continuous data stream where the model adapts to temporal distribution shift.

---

## 🧪 Expected Results

On 2000 synthetic samples with default config:
- **Test Accuracy:** ~99–100%
- **F1 Macro:** ~99–100%
- **Training time:** ~30s (CPU)
- **EA search time:** ~2–5 min (CPU, pop=10, gen=5)

> Note: High accuracy is expected on synthetic data since patterns are well-separated.
> On real clinical data (e.g. PhysioNet), performance will differ.

---

## 🏥 Using Real Data (PhysioNet)

To swap in real data:
1. Download from https://physionet.org/content/mimiciii-demo/1.4/
2. Implement a custom `load_sequences()` that reads your CSV format
3. Ensure output shape is `(N, time_steps, 5)` and labels are integers `0..4`
4. Pass the same `data` dict to `Trainer` and `Evaluator`

---

## 📝 License
MIT — for educational / research purposes.
