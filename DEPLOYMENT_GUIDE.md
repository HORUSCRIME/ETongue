# E-TONGUE ML SYSTEM DEPLOYMENT GUIDE

## Quick Start

### 1. Training the Model
```bash
# Using synthetic data for testing
python run_training.py --synthetic --model_type cnn --epochs 50 --explainability

# Using real data
python run_training.py --data_path data/spectral_data.csv --model_type ensemble --epochs 200
```

### 2. API Deployment
```bash
# Local development
uvicorn deployment.api:app --reload --host 0.0.0.0 --port 8000

# Docker deployment
docker-compose -f docker/docker-compose.yml up -d
```

### 3. Making Predictions
```python
import requests
import numpy as np

# Generate test spectrum
spectrum = np.random.randn(2150).tolist()

# API request
response = requests.post("http://localhost:8000/predict", 
                        json={"spectrum": spectrum, "sample_id": "test_001"})

result = response.json()
print(f"Predicted tastes: {result['tastes']}")
print(f"Confidence: {result['confidence']:.3f}")
```

## Performance Benchmarks

### Model Performance Targets
- **Accuracy**: >88%
- **Macro F1**: >85%
- **Calibration Error**: <5%
- **Inference Time**: <50ms per sample
- **Model Size**: <25MB compressed

### API Performance
- **Throughput**: >100 requests/second
- **Latency**: <100ms (95th percentile)
- **Memory Usage**: <512MB
- **Uptime**: >99.9%

## Production Checklist

### Model Validation
- [ ] Cross-validation F1 > 0.85
- [ ] Calibration error < 0.05
- [ ] No data leakage detected
- [ ] Drift detection implemented
- [ ] Model compression applied

### API Readiness
- [ ] Health checks implemented
- [ ] Error handling robust
- [ ] Input validation complete
- [ ] Rate limiting configured
- [ ] Monitoring enabled

### Security
- [ ] Input sanitization
- [ ] Authentication implemented
- [ ] HTTPS enabled
- [ ] Secrets management
- [ ] Audit logging

### Scalability
- [ ] Horizontal scaling tested
- [ ] Load balancing configured
- [ ] Caching implemented
- [ ] Database optimization
- [ ] Resource monitoring

## Monitoring and Maintenance

### Key Metrics to Monitor
1. **Model Performance**
   - Prediction accuracy drift
   - Confidence score distribution
   - Feature drift detection
   - Calibration degradation

2. **System Performance**
   - API response times
   - Memory usage
   - CPU utilization
   - Error rates

3. **Business Metrics**
   - Prediction volume
   - User satisfaction
   - Model usage patterns
   - Cost per prediction

### Retraining Triggers
- Accuracy drops below 85%
- Drift score exceeds threshold
- New taste categories identified
- Significant data distribution shift

## Troubleshooting

### Common Issues

**High Memory Usage**
```bash
# Check model size
ls -lh models/
# Optimize with quantization
python -c "from models.spectral_cnn import quantize_model; quantize_model(model)"
```

**Slow Predictions**
```bash
# Profile inference
python -m cProfile -o profile.stats deployment/api.py
# Check GPU utilization
nvidia-smi
```

**Poor Calibration**
```python
# Recalibrate model
from sklearn.calibration import CalibratedClassifierCV
calibrated_model = CalibratedClassifierCV(model, method='isotonic')
```

### Performance Optimization

**Model Optimization**
- Pruning: 30% structured pruning on conv layers
- Quantization: INT8 post-training quantization  
- Distillation: Teacher-student with α=0.7, T=4
- ONNX conversion for faster inference

**API Optimization**
- Connection pooling
- Response compression
- Async processing
- Result caching
- Batch processing

## Continuous Integration

### Automated Testing
```yaml
# .github/workflows/test.yml
name: E-Tongue ML Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - name: Setup Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.9
    - name: Install dependencies
      run: pip install -r requirements.txt
    - name: Run tests
      run: pytest tests/ -v --cov=.
    - name: Model validation
      run: python run_training.py --synthetic --epochs 5
```

### Model Deployment Pipeline
1. **Development**: Local training and validation
2. **Staging**: Automated testing with synthetic data
3. **Production**: A/B testing with gradual rollout
4. **Monitoring**: Continuous performance tracking

## Cost Optimization

### Infrastructure Costs
- **CPU-only inference**: $0.10 per 1000 predictions
- **GPU acceleration**: $0.05 per 1000 predictions (high volume)
- **Serverless**: $0.20 per 1000 predictions (low volume)

### Model Efficiency
- Reduce model size by 70% with quantization
- 3x speedup with ONNX optimization
- 50% memory reduction with pruning

## Support and Documentation

### API Documentation
- Interactive docs: http://localhost:8000/docs
- OpenAPI spec: http://localhost:8000/openapi.json

### Model Documentation
- Architecture details: `models/README.md`
- Training logs: `outputs/training_history.png`
- Performance metrics: `outputs/evaluation_report.json`

### Contact Information
- Technical issues: Create GitHub issue
- Performance questions: Check monitoring dashboard
- Feature requests: Submit enhancement proposal