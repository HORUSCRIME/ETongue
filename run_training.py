#!/usr/bin/env python3
"""
E-Tongue ML Training Pipeline
Complete training script for taste prediction from spectral data
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.preprocessing_simple import SimpleSpectralPreprocessor as SpectralPreprocessor
from data.preprocessing import DataAugmentation
from models.spectral_cnn import SpectralCNN, SpectralTransformer
from models.ensemble import HybridEnsemble, XGBoostTasteClassifier, PLSDAClassifier
from training.train import TasteTrainer, TasteDataset, cross_validate_model
from training.evaluate import TasteEvaluator, evaluate_pytorch_model
from analysis.explainability import comprehensive_explainability_analysis

def load_data(data_path, format='csv'):
    """Load spectral data from various formats"""
    print(f"Loading data from {data_path}...")
    
    if format == 'csv':
        # Expected CSV format: wavelengths as columns, samples as rows
        # Last 8 columns should be taste labels
        data = pd.read_csv(data_path)
        
        # Separate features and labels
        X = data.iloc[:, :-8].values  # Spectral data
        y = data.iloc[:, -8:].values  # Taste labels
        wavelengths = np.array([float(col) for col in data.columns[:-8]])
        
    elif format == 'npy':
        # Load from numpy files
        data = np.load(data_path, allow_pickle=True).item()
        X = data['spectra']
        y = data['labels']
        wavelengths = data.get('wavelengths', np.linspace(350, 2500, X.shape[1]))
    
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    print(f"Loaded {X.shape[0]} samples with {X.shape[1]} wavelengths")
    print(f"Label distribution:\n{pd.DataFrame(y).sum()}")
    
    return X, y, wavelengths

def create_synthetic_data(n_samples=6400, n_wavelengths=2150, noise_level=0.1):
    """Create synthetic spectral data for testing"""
    print("Creating synthetic data for testing...")
    
    wavelengths = np.linspace(350, 2500, n_wavelengths)
    X = np.zeros((n_samples, n_wavelengths))
    y = np.zeros((n_samples, 8))
    
    taste_profiles = {
        'sweet': {'peaks': [1450, 1900], 'width': 50, 'intensity': 2.0},
        'salty': {'peaks': [400, 800], 'width': 30, 'intensity': 1.5},
        'sour': {'peaks': [1200, 1700], 'width': 40, 'intensity': 1.8},
        'bitter': {'peaks': [500, 1100], 'width': 60, 'intensity': 1.2},
        'umami': {'peaks': [600, 1300], 'width': 45, 'intensity': 1.4},
        'astringent': {'peaks': [700, 1500], 'width': 35, 'intensity': 1.6},
        'bland': {'peaks': [], 'width': 0, 'intensity': 0.5},
        'mixed': {'peaks': [800, 1400, 2000], 'width': 25, 'intensity': 1.0}
    }
    
    for i in range(n_samples):
        # Random baseline
        baseline = np.random.normal(1.0, 0.1, n_wavelengths)
        spectrum = baseline.copy()
        
        # Randomly select 1-3 tastes
        n_tastes = np.random.choice([1, 2, 3], p=[0.6, 0.3, 0.1])
        selected_tastes = np.random.choice(8, n_tastes, replace=False)
        
        for taste_idx in selected_tastes:
            taste_name = list(taste_profiles.keys())[taste_idx]
            profile = taste_profiles[taste_name]
            
            y[i, taste_idx] = 1
            
            # Add spectral peaks
            for peak_wl in profile['peaks']:
                peak_idx = np.argmin(np.abs(wavelengths - peak_wl))
                width = profile['width']
                intensity = profile['intensity']
                
                # Gaussian peak
                peak_range = slice(max(0, peak_idx - width), min(n_wavelengths, peak_idx + width))
                x_range = np.arange(len(spectrum[peak_range]))
                center = width if peak_idx >= width else peak_idx
                
                if len(x_range) > 0:
                    gaussian = intensity * np.exp(-0.5 * ((x_range - center) / (width/3))**2)
                    spectrum[peak_range] += gaussian
        
        # Add noise
        spectrum += np.random.normal(0, noise_level, n_wavelengths)
        X[i] = spectrum
    
    return X, y, wavelengths

def main():
    parser = argparse.ArgumentParser(description='E-Tongue ML Training Pipeline')
    parser.add_argument('--data_path', type=str, help='Path to spectral data file')
    parser.add_argument('--data_format', type=str, default='csv', choices=['csv', 'npy'])
    parser.add_argument('--synthetic', action='store_true', help='Use synthetic data for testing')
    parser.add_argument('--model_type', type=str, default='cnn', choices=['cnn', 'transformer', 'ensemble'])
    parser.add_argument('--epochs', type=int, default=200, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--cv_folds', type=int, default=5, help='Cross-validation folds')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Output directory')
    parser.add_argument('--explainability', action='store_true', help='Run explainability analysis')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load or create data
    if args.synthetic:
        X, y, wavelengths = create_synthetic_data()
    else:
        if args.data_path is None:
            raise ValueError("Must provide --data_path or use --synthetic")
        X, y, wavelengths = load_data(args.data_path, args.data_format)
    
    print(f"\n=== E-TONGUE ML TRAINING PIPELINE ===")
    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Model type: {args.model_type}")
    
    # 1. Preprocessing
    print("\n1. PREPROCESSING SPECTRAL DATA")
    preprocessor = SpectralPreprocessor(wavelength_range=(wavelengths.min(), wavelengths.max()))
    
    # Fit preprocessor and transform data
    X_processed, valid_mask = preprocessor.fit_transform(X, wavelengths)
    y_processed = y[valid_mask]
    
    print(f"Processed data shape: {X_processed.shape}")
    print(f"Removed {np.sum(~valid_mask)} outlier samples")
    
    # Save preprocessor
    joblib.dump(preprocessor, os.path.join(args.output_dir, 'preprocessor.pkl'))
    
    # 2. Data splitting
    print("\n2. SPLITTING DATA")
    # Stratify by dominant taste
    stratify_labels = np.argmax(y_processed, axis=1)
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_processed, y_processed, test_size=0.3, random_state=42, 
        stratify=stratify_labels
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42,
        stratify=np.argmax(y_temp, axis=1)
    )
    
    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    # 3. Model training
    print(f"\n3. TRAINING {args.model_type.upper()} MODEL")
    
    if args.model_type == 'cnn':
        # Train CNN model
        model = SpectralCNN(input_length=X_processed.shape[1], num_classes=8)
        
        # Create datasets
        train_dataset = TasteDataset(X_train, y_train, augment=True)
        val_dataset = TasteDataset(X_val, y_val)
        test_dataset = TasteDataset(X_test, y_test)
        
        # Create data loaders
        from torch.utils.data import DataLoader
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
        
        # Train model
        trainer = TasteTrainer(model)
        history = trainer.train(train_loader, val_loader, epochs=args.epochs, lr=args.lr)
        
        # Save model
        torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_cnn_model.pth'))
        
        # Evaluate
        y_true, y_pred, y_proba = evaluate_pytorch_model(model, test_loader)
        
    elif args.model_type == 'transformer':
        # Train Transformer model
        model = SpectralTransformer(input_length=X_processed.shape[1], num_classes=8)
        
        # Similar training process as CNN
        train_dataset = TasteDataset(X_train, y_train, augment=True)
        val_dataset = TasteDataset(X_val, y_val)
        test_dataset = TasteDataset(X_test, y_test)
        
        from torch.utils.data import DataLoader
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
        
        trainer = TasteTrainer(model)
        history = trainer.train(train_loader, val_loader, epochs=args.epochs, lr=args.lr)
        
        torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_transformer_model.pth'))
        
        y_true, y_pred, y_proba = evaluate_pytorch_model(model, test_loader)
        
    elif args.model_type == 'ensemble':
        # Train ensemble model
        print("Training XGBoost component...")
        xgb_model = XGBoostTasteClassifier()
        xgb_model.fit(X_train, y_train)
        
        print("Training PLS-DA component...")
        pls_model = PLSDAClassifier()
        pls_model.fit(X_train, y_train)
        
        # Create CNN for ensemble
        cnn_model = SpectralCNN(input_length=X_processed.shape[1], num_classes=8)
        train_dataset = TasteDataset(X_train, y_train)
        val_dataset = TasteDataset(X_val, y_val)
        
        from torch.utils.data import DataLoader
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        
        trainer = TasteTrainer(cnn_model)
        trainer.train(train_loader, val_loader, epochs=100)  # Shorter training for ensemble
        
        # Create hybrid ensemble
        ensemble = HybridEnsemble(cnn_model)
        ensemble.fit(X_train, X_train, y_train)  # Using processed features for both
        
        # Evaluate ensemble
        y_proba = ensemble.predict_proba(X_test, X_test)
        y_pred = (y_proba > 0.5).astype(int)
        y_true = y_test
        
        # Save ensemble
        joblib.dump(ensemble, os.path.join(args.output_dir, 'ensemble_model.pkl'))
    
    # 4. Evaluation
    print("\n4. EVALUATION")
    evaluator = TasteEvaluator()
    
    # Generate comprehensive report
    report = evaluator.generate_classification_report(y_true, y_pred, y_proba)
    
    # Print key metrics
    print(f"Accuracy: {report['metrics']['accuracy']:.4f}")
    print(f"Macro F1: {report['metrics']['macro_f1']:.4f}")
    print(f"Macro AUC: {report['metrics'].get('macro_auc', 'N/A')}")
    if 'calibration_error' in report:
        print(f"Calibration Error: {report['calibration_error']:.4f}")
    
    # Save evaluation plots
    evaluator.plot_confusion_matrices(y_true, y_pred, 
                                    save_path=os.path.join(args.output_dir, 'confusion_matrices.png'))
    
    if y_proba is not None:
        evaluator.plot_roc_curves(y_true, y_proba,
                                save_path=os.path.join(args.output_dir, 'roc_curves.png'))
        evaluator.plot_calibration_curves(y_true, y_proba,
                                        save_path=os.path.join(args.output_dir, 'calibration_curves.png'))
    
    # Save detailed report
    import json
    with open(os.path.join(args.output_dir, 'evaluation_report.json'), 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        json_report = {}
        for key, value in report.items():
            if key == 'confusion_matrices':
                json_report[key] = {k: v.tolist() for k, v in value.items()}
            elif isinstance(value, dict):
                json_report[key] = {k: float(v) if isinstance(v, np.number) else v 
                                  for k, v in value.items()}
            else:
                json_report[key] = float(value) if isinstance(value, np.number) else value
        json.dump(json_report, f, indent=2)
    
    # 5. Cross-validation (optional)
    if args.cv_folds > 1:
        print(f"\n5. CROSS-VALIDATION ({args.cv_folds} folds)")
        if args.model_type in ['cnn', 'transformer']:
            model_class = SpectralCNN if args.model_type == 'cnn' else SpectralTransformer
            cv_scores = cross_validate_model(
                model_class, X_processed, y_processed, 
                cv_folds=args.cv_folds, 
                input_length=X_processed.shape[1], num_classes=8
            )
            
            print("Cross-validation results:")
            for metric, scores in cv_scores.items():
                print(f"{metric.upper()}: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    
    # 6. Explainability analysis (optional)
    if args.explainability and args.model_type in ['cnn', 'transformer']:
        print("\n6. EXPLAINABILITY ANALYSIS")
        try:
            results = comprehensive_explainability_analysis(
                model, preprocessor, X_test, y_true, y_pred,
                sample_indices=np.random.choice(len(X_test), 3, replace=False),
                save_dir=args.output_dir
            )
            
            # Save explainability results
            joblib.dump(results, os.path.join(args.output_dir, 'explainability_results.pkl'))
            
        except Exception as e:
            print(f"Explainability analysis failed: {e}")
    
    print(f"\n=== TRAINING COMPLETED ===")
    print(f"Results saved to: {args.output_dir}")
    print(f"Key files:")
    print(f"  - Model: best_{args.model_type}_model.pth")
    print(f"  - Preprocessor: preprocessor.pkl")
    print(f"  - Evaluation: evaluation_report.json")
    print(f"  - Plots: *.png files")

if __name__ == "__main__":
    main()