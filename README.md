# E-TONGUE ML SYSTEM: HIGH-PERFORMANCE TASTE PREDICTION

## 1. PROBLEM DEFINITION

**Task**: Predict taste categories from powdered food samples using NIR/Vis spectrometer data (350-2500nm range).

**Input**: Spectral intensities [N_samples × N_wavelengths] where N_wavelengths = 2150 (1nm resolution)
**Output**: Multi-label taste classification across 8 categories: [sweet, salty, sour, bitter, umami, astringent, bland, mixed]
**Preprocessing**: Chemometric-grade spectral preprocessing with drift correction
**Architecture**: 1D-CNN with spectral attention mechanism

## 2. DATASET SPECIFICATION

### Sample Requirements
- **Minimum samples per class**: 500 pure taste samples + 300 mixed combinations
- **Total dataset size**: 6,400 samples
- **Class distribution**:
  - Pure tastes: 500 each (sweet, salty, sour, bitter, umami, astringent, bland) = 3,500
  - Binary mixtures: 50 each × 21 combinations = 1,050  
  - Ternary mixtures: 30 each × 35 combinations = 1,050
  - Complex mixtures: 800 samples

### Spectral Requirements
- **Range**: 350-2500nm (NIR-Vis)
- **Resolution**: 1nm (2150 data points)
- **SNR**: >1000:1
- **Acquisition**: 3 replicates per sample, 10 scans averaged
- **Temperature**: 25±1°C
- **Humidity**: <60% RH

### Metadata Schema
```
sample_id, taste_labels, concentration_ppm, pH, moisture_%, temperature_C, 
acquisition_date, instrument_id, operator_id, batch_id
```

## 3. PREPROCESSING PIPELINE

### Stage 1: Quality Control
1. **Wavelength alignment**: Cubic spline interpolation to standard grid
2. **Outlier detection**: Mahalanobis distance > 3σ removal
3. **Instrument drift correction**: EMSC (Extended Multiplicative Scatter Correction)

### Stage 2: Spectral Preprocessing
1. **Baseline correction**: Asymmetric Least Squares (λ=10^6, p=0.01)
2. **Normalization**: Standard Normal Variate (SNV)
3. **Smoothing**: Savitzky-Golay (window=15, poly=3)
4. **Derivatives**: 1st and 2nd order (gap=5)

### Stage 3: Feature Engineering
1. **PCA compression**: Retain 99.5% variance (~150 components)
2. **Spectral regions**: Extract key bands [400-700nm, 1400-1500nm, 1900-2000nm]

## 4. MODEL ARCHITECTURES

### Primary: Spectral-CNN with Attention
```
Input: [batch, 2150, 1]
Conv1D(64, kernel=15, stride=2) → BatchNorm → ReLU → Dropout(0.1)
Conv1D(128, kernel=11, stride=2) → BatchNorm → ReLU → Dropout(0.1)  
Conv1D(256, kernel=7, stride=2) → BatchNorm → ReLU → Dropout(0.2)
Conv1D(512, kernel=5, stride=2) → BatchNorm → ReLU → Dropout(0.2)
GlobalAvgPool → Attention(heads=8, dim=512)
Dense(256) → ReLU → Dropout(0.3)
Dense(8) → Sigmoid
```

### Alternative A: XGBoost Ensemble
- **n_estimators**: 1000
- **max_depth**: 8
- **learning_rate**: 0.05
- **subsample**: 0.8
- **colsample_bytree**: 0.8

### Alternative B: PLS-DA
- **Components**: 15
- **Cross-validation**: 10-fold
- **Scaling**: Unit variance

## 5. TRAINING STRATEGY

### Loss Function
```python
# Multi-label with class weights
pos_weight = torch.tensor([2.1, 1.8, 1.9, 2.0, 2.5, 2.3, 1.2, 1.5])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
```

### Optimization
- **Optimizer**: AdamW (lr=1e-3, weight_decay=1e-4)
- **Schedule**: CosineAnnealingWarmRestarts(T_0=10, T_mult=2)
- **Batch size**: 32
- **Epochs**: 200
- **Early stopping**: Patience=15 on validation F1

### Data Splits
- **Train**: 70% (4,480 samples)
- **Validation**: 15% (960 samples)  
- **Test**: 15% (960 samples)
- **Stratified by taste combinations**

## 6. EVALUATION FRAMEWORK

### Primary Metrics
- **Macro-F1**: Target >0.85
- **Accuracy**: Target >0.88
- **Per-class AUC**: Target >0.90
- **Calibration error**: Target <0.05

### Diagnostic Metrics
- **Confusion matrices** per taste
- **Precision-Recall curves**
- **ROC curves with confidence intervals**
- **Reliability diagrams**

## 7. CHEMICAL-REASONING LAYER

### Hybrid Architecture
1. **Primary CNN**: Direct spectral → taste mapping
2. **Chemical predictor**: Spectral → [sugar_%, acid_%, salt_%, alkaloid_ppm]
3. **Rule mapper**: Chemical composition → taste probabilities
4. **Ensemble**: Weighted combination (0.7 CNN + 0.3 chemical)

### Chemical Rules
```python
taste_rules = {
    'sweet': lambda x: sigmoid(x['sugar'] - 2.0),
    'sour': lambda x: sigmoid(x['acid'] - 0.5), 
    'salty': lambda x: sigmoid(x['salt'] - 1.0),
    'bitter': lambda x: sigmoid(x['alkaloid'] - 50.0)
}
```

## 8. DEPLOYMENT DESIGN

### API Specification
```
POST /predict
Input: {"spectrum": [2150 floats], "metadata": {...}}
Output: {"tastes": {"sweet": 0.85, "salty": 0.12, ...}, "confidence": 0.91}
Latency: <100ms
Memory: <512MB
```

### Model Compression
- **Pruning**: 30% structured pruning on conv layers
- **Quantization**: INT8 post-training quantization
- **Distillation**: Teacher-student with α=0.7, T=4

## 9. ERROR ANALYSIS

### Diagnostic Tools
1. **Spectral saliency**: Integrated gradients on wavelength importance
2. **SHAP values**: Feature importance for each prediction
3. **t-SNE clustering**: Visualize spectral similarity vs taste confusion
4. **Drift detection**: KL-divergence monitoring on PCA space

### Failure Modes
- **Low concentration samples**: Increase acquisition time
- **Mixed tastes**: Improve multi-label threshold tuning
- **Novel compounds**: Trigger active learning pipeline

## 10. IMPLEMENTATION DELIVERABLES

### Code Structure
```
etongue/
├── data/
│   ├── preprocessing.py
│   ├── augmentation.py
│   └── loader.py
├── models/
│   ├── spectral_cnn.py
│   ├── ensemble.py
│   └── chemical_mapper.py
├── training/
│   ├── train.py
│   ├── evaluate.py
│   └── hyperopt.py
├── deployment/
│   ├── api.py
│   ├── inference.py
│   └── monitoring.py
└── analysis/
    ├── explainability.py
    ├── drift_detection.py
    └── error_analysis.py
```

### Performance Targets
- **Training time**: <4 hours on V100
- **Inference**: <50ms per sample
- **Model size**: <25MB compressed
- **Accuracy**: >88% on test set
- **Calibration**: ECE <0.05




