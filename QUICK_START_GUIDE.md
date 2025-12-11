# E-TONGUE ML SYSTEM - QUICK START GUIDE

## 🚀 How to Run the Project

### Prerequisites
- Python 3.9+
- Windows 10/11 (current setup)
- 8GB+ RAM recommended
- Optional: NVIDIA GPU for faster training

### 1. Environment Setup

#### Option A: Use Existing Virtual Environment
```cmd
# Activate the existing environment
cd d:\ETongue
myenv\Scripts\activate
```

#### Option B: Create New Environment
```cmd
# Create new virtual environment
python -m venv etongue_env
etongue_env\Scripts\activate

# Install dependencies
pip install -r requirements_minimal.txt
```

### 2. Quick Test Run (Recommended First Step)

#### Generate Sample Data & Train Model
```cmd
# Generate synthetic data for testing
python generate_sample_data.py

# Quick training run (5 minutes)
python run_training.py --synthetic --model_type cnn --epochs 10 --batch_size 16
```

### 3. Full Training Pipeline

#### Train CNN Model (Recommended)
```cmd
# Full CNN training with synthetic data
python run_training.py --synthetic --model_type cnn --epochs 50 --explainability --output_dir outputs/cnn_run

# With real data (if available)
python run_training.py --data_path data/spectral_data.csv --model_type cnn --epochs 200
```

#### Train Ensemble Model (Best Performance)
```cmd
# Ensemble training (CNN + XGBoost + PLS-DA)
python run_training.py --synthetic --model_type ensemble --epochs 100 --output_dir outputs/ensemble_run
```

#### Train Transformer Model (Experimental)
```cmd
# Transformer-based model
python run_training.py --synthetic --model_type transformer --epochs 50 --output_dir outputs/transformer_run
```

### 4. API Deployment

#### Local API Server
```cmd
# Start the API server
uvicorn deployment.api:app --reload --host 0.0.0.0 --port 8000

# Access API documentation
# Open browser: http://localhost:8000/docs
```

#### Docker Deployment
```cmd
# Build and run with Docker
cd docker
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f etongue-api
```

### 5. Making Predictions

#### Python API Client
```python
import requests
import numpy as np

# Generate test spectrum (2150 wavelengths)
spectrum = np.random.randn(2150).tolist()

# Make prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={"spectrum": spectrum, "sample_id": "test_001"}
)

result = response.json()
print(f"Predicted tastes: {result['tastes']}")
print(f"Confidence: {result['confidence']:.3f}")
```

#### cURL Command
```cmd
curl -X POST "http://localhost:8000/predict" ^
     -H "Content-Type: application/json" ^
     -d "{\"spectrum\": [1.0, 1.1, 0.9, ...], \"sample_id\": \"test\"}"
```

## 📊 Expected Results

### Training Performance Targets
- **Accuracy**: >88%
- **Macro F1**: >85%
- **Training Time**: 10-60 minutes (depending on model)
- **Model Size**: <25MB

### API Performance
- **Response Time**: <100ms
- **Throughput**: >100 requests/second
- **Memory Usage**: <512MB

## 🔧 Common Commands

### Training Commands
```cmd
# Quick test (2 minutes)
python run_training.py --synthetic --epochs 5 --batch_size 32

# Full training with cross-validation
python run_training.py --synthetic --cv_folds 5 --epochs 100

# Training with explainability analysis
python run_training.py --synthetic --explainability --epochs 50
```

### Data Commands
```cmd
# Generate sample data
python generate_sample_data.py

# Check data format
python -c "import pandas as pd; print(pd.read_csv('data/sample_spectral_data.csv').info())"
```

### API Commands
```cmd
# Start API server
uvicorn deployment.api:app --host 0.0.0.0 --port 8000

# Test API health
curl http://localhost:8000/health

# Get API info
curl http://localhost:8000/info
```

## 📁 Output Files

After training, check the `outputs/` directory for:
- `best_cnn_model.pth` - Trained model weights
- `preprocessor.pkl` - Data preprocessing pipeline
- `evaluation_report.json` - Performance metrics
- `confusion_matrices.png` - Classification results
- `roc_curves.png` - ROC analysis
- `calibration_curves.png` - Model calibration

## 🐛 Troubleshooting

### Common Issues

#### 1. Import Errors
```cmd
# Fix Python path
set PYTHONPATH=d:\ETongue
python run_training.py --synthetic
```

#### 2. Memory Issues
```cmd
# Reduce batch size
python run_training.py --synthetic --batch_size 8 --epochs 10
```

#### 3. CUDA Issues (GPU)
```cmd
# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# Force CPU training
python run_training.py --synthetic --device cpu
```

#### 4. Port Already in Use
```cmd
# Use different port
uvicorn deployment.api:app --port 8001
```

### Performance Optimization
```cmd
# Fast training for testing
python run_training.py --synthetic --epochs 5 --batch_size 64

# Production training
python run_training.py --data_path real_data.csv --epochs 200 --batch_size 32 --cv_folds 10
```

## 📈 Monitoring

### Check Training Progress
```python
# Monitor training logs
tail -f outputs/training.log

# Plot training history
python -c "
import matplotlib.pyplot as plt
import json
with open('outputs/training_history.json') as f:
    history = json.load(f)
plt.plot(history['train_loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Val Loss')
plt.legend()
plt.show()
"
```

### API Monitoring
```cmd
# Check API status
curl http://localhost:8000/health

# Monitor API logs
docker-compose logs -f etongue-api
```

## 🎯 Next Steps

1. **Start with synthetic data** to verify setup
2. **Train a simple CNN model** (10-20 epochs)
3. **Deploy the API** locally
4. **Test predictions** with sample data
5. **Scale up** with real spectral data
6. **Deploy to production** with Docker

## 📞 Support

- **Documentation**: Check `DEPLOYMENT_GUIDE.md` for detailed info
- **API Docs**: http://localhost:8000/docs (when API is running)
- **Issues**: Create GitHub issue for bugs
- **Performance**: Check monitoring dashboard

---

**Quick Start Summary:**
```cmd
# 1. Activate environment
myenv\Scripts\activate

# 2. Generate data & train
python generate_sample_data.py
python run_training.py --synthetic --epochs 10

# 3. Start API
uvicorn deployment.api:app --port 8000

# 4. Test prediction
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"spectrum\": [...]}"
```