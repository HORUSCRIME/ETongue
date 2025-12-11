import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
import torch
import torch.nn.functional as F
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class TasteEvaluator:
    def __init__(self, taste_labels=None):
        if taste_labels is None:
            self.taste_labels = ['sweet', 'salty', 'sour', 'bitter', 'umami', 'astringent', 'bland', 'mixed']
        else:
            self.taste_labels = taste_labels
        self.n_classes = len(self.taste_labels)
    
    def compute_metrics(self, y_true, y_pred, y_proba=None):
        """Compute comprehensive evaluation metrics"""
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['macro_f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['micro_f1'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
        metrics['weighted_f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        for i, taste in enumerate(self.taste_labels):
            metrics[f'{taste}_precision'] = precision[i]
            metrics[f'{taste}_recall'] = recall[i]
            metrics[f'{taste}_f1'] = f1_per_class[i]
        
        # AUC metrics (if probabilities provided)
        if y_proba is not None:
            try:
                # Macro AUC
                auc_scores = []
                for i in range(self.n_classes):
                    if len(np.unique(y_true[:, i])) > 1:
                        auc = roc_auc_score(y_true[:, i], y_proba[:, i])
                        auc_scores.append(auc)
                        metrics[f'{self.taste_labels[i]}_auc'] = auc
                
                metrics['macro_auc'] = np.mean(auc_scores)
                
                # Micro AUC
                metrics['micro_auc'] = roc_auc_score(y_true.ravel(), y_proba.ravel())
                
            except Exception as e:
                print(f"Warning: Could not compute AUC scores: {e}")
        
        return metrics
    
    def plot_confusion_matrices(self, y_true, y_pred, save_path=None):
        """Plot confusion matrix for each taste class"""
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        for i, taste in enumerate(self.taste_labels):
            cm = confusion_matrix(y_true[:, i], y_pred[:, i])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'],
                       ax=axes[i])
            axes[i].set_title(f'{taste.capitalize()} Taste')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curves(self, y_true, y_proba, save_path=None):
        """Plot ROC curves for each taste class"""
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        for i, taste in enumerate(self.taste_labels):
            if len(np.unique(y_true[:, i])) > 1:
                fpr, tpr, _ = roc_curve(y_true[:, i], y_proba[:, i])
                auc = roc_auc_score(y_true[:, i], y_proba[:, i])
                
                axes[i].plot(fpr, tpr, label=f'AUC = {auc:.3f}')
                axes[i].plot([0, 1], [0, 1], 'k--', alpha=0.5)
                axes[i].set_xlabel('False Positive Rate')
                axes[i].set_ylabel('True Positive Rate')
                axes[i].set_title(f'{taste.capitalize()} ROC Curve')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_precision_recall_curves(self, y_true, y_proba, save_path=None):
        """Plot Precision-Recall curves for each taste class"""
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        for i, taste in enumerate(self.taste_labels):
            if len(np.unique(y_true[:, i])) > 1:
                precision, recall, _ = precision_recall_curve(y_true[:, i], y_proba[:, i])
                
                axes[i].plot(recall, precision)
                axes[i].set_xlabel('Recall')
                axes[i].set_ylabel('Precision')
                axes[i].set_title(f'{taste.capitalize()} PR Curve')
                axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_calibration_curves(self, y_true, y_proba, n_bins=10, save_path=None):
        """Plot calibration curves to assess probability calibration"""
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        for i, taste in enumerate(self.taste_labels):
            if len(np.unique(y_true[:, i])) > 1:
                fraction_pos, mean_pred = calibration_curve(
                    y_true[:, i], y_proba[:, i], n_bins=n_bins
                )
                
                axes[i].plot(mean_pred, fraction_pos, 's-', label='Model')
                axes[i].plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
                axes[i].set_xlabel('Mean Predicted Probability')
                axes[i].set_ylabel('Fraction of Positives')
                axes[i].set_title(f'{taste.capitalize()} Calibration')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def compute_calibration_error(self, y_true, y_proba, n_bins=10):
        """Compute Expected Calibration Error (ECE)"""
        ece_scores = []
        
        for i in range(self.n_classes):
            if len(np.unique(y_true[:, i])) > 1:
                bin_boundaries = np.linspace(0, 1, n_bins + 1)
                bin_lowers = bin_boundaries[:-1]
                bin_uppers = bin_boundaries[1:]
                
                ece = 0
                for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
                    in_bin = (y_proba[:, i] > bin_lower) & (y_proba[:, i] <= bin_upper)
                    prop_in_bin = in_bin.mean()
                    
                    if prop_in_bin > 0:
                        accuracy_in_bin = y_true[:, i][in_bin].mean()
                        avg_confidence_in_bin = y_proba[:, i][in_bin].mean()
                        ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                
                ece_scores.append(ece)
        
        return np.mean(ece_scores)
    
    def analyze_prediction_confidence(self, y_proba, y_pred, y_true):
        """Analyze prediction confidence and uncertainty"""
        # Entropy-based uncertainty
        entropy = -np.sum(y_proba * np.log(y_proba + 1e-8), axis=1)
        
        # Max probability confidence
        max_prob = np.max(y_proba, axis=1)
        
        # Prediction correctness
        correct = (y_pred == y_true).all(axis=1)
        
        # Analysis
        confidence_analysis = {
            'mean_entropy_correct': np.mean(entropy[correct]),
            'mean_entropy_incorrect': np.mean(entropy[~correct]),
            'mean_confidence_correct': np.mean(max_prob[correct]),
            'mean_confidence_incorrect': np.mean(max_prob[~correct])
        }
        
        return confidence_analysis
    
    def generate_classification_report(self, y_true, y_pred, y_proba=None):
        """Generate comprehensive classification report"""
        report = {}
        
        # Basic metrics
        metrics = self.compute_metrics(y_true, y_pred, y_proba)
        report['metrics'] = metrics
        
        # Calibration error
        if y_proba is not None:
            report['calibration_error'] = self.compute_calibration_error(y_true, y_proba)
            report['confidence_analysis'] = self.analyze_prediction_confidence(y_proba, y_pred, y_true)
        
        # Per-class confusion matrices
        report['confusion_matrices'] = {}
        for i, taste in enumerate(self.taste_labels):
            cm = confusion_matrix(y_true[:, i], y_pred[:, i])
            report['confusion_matrices'][taste] = cm
        
        # Statistical significance tests
        report['statistical_tests'] = self.perform_statistical_tests(y_true, y_pred)
        
        return report
    
    def perform_statistical_tests(self, y_true, y_pred):
        """Perform statistical significance tests"""
        tests = {}
        
        # McNemar's test for paired predictions (if comparing two models)
        # Chi-square test for independence
        for i, taste in enumerate(self.taste_labels):
            # Chi-square test
            cm = confusion_matrix(y_true[:, i], y_pred[:, i])
            if cm.shape == (2, 2):
                chi2, p_value = stats.chi2_contingency(cm)[:2]
                tests[f'{taste}_chi2_pvalue'] = p_value
        
        return tests
    
    def compare_models(self, models_results):
        """Compare multiple models' performance"""
        comparison = pd.DataFrame()
        
        for model_name, (y_true, y_pred, y_proba) in models_results.items():
            metrics = self.compute_metrics(y_true, y_pred, y_proba)
            metrics['model'] = model_name
            comparison = pd.concat([comparison, pd.DataFrame([metrics])], ignore_index=True)
        
        return comparison
    
    def plot_model_comparison(self, comparison_df, metrics=['accuracy', 'macro_f1', 'macro_auc']):
        """Plot model comparison"""
        fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 4))
        if len(metrics) == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            if metric in comparison_df.columns:
                comparison_df.plot(x='model', y=metric, kind='bar', ax=axes[i])
                axes[i].set_title(f'{metric.replace("_", " ").title()}')
                axes[i].set_ylabel('Score')
                axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()

def evaluate_pytorch_model(model, test_loader, device=None):
    """Evaluate PyTorch model on test set"""
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    """Evaluate PyTorch model on test set"""
    model.eval()
    all_preds = []
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            # Convert to probabilities
            probs = torch.sigmoid(output)
            preds = (probs > 0.5).float()
            
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_targets.append(target.cpu().numpy())
    
    y_pred = np.vstack(all_preds)
    y_proba = np.vstack(all_probs)
    y_true = np.vstack(all_targets)
    
    return y_true, y_pred, y_proba

if __name__ == "__main__":
    # Example usage
    evaluator = TasteEvaluator()
    
    # Generate dummy data for demonstration
    n_samples = 1000
    n_classes = 8
    
    y_true = np.random.randint(0, 2, (n_samples, n_classes))
    y_proba = np.random.rand(n_samples, n_classes)
    y_pred = (y_proba > 0.5).astype(int)
    
    # Generate comprehensive evaluation report
    report = evaluator.generate_classification_report(y_true, y_pred, y_proba)
    
    # Print key metrics
    print("=== EVALUATION RESULTS ===")
    print(f"Accuracy: {report['metrics']['accuracy']:.4f}")
    print(f"Macro F1: {report['metrics']['macro_f1']:.4f}")
    print(f"Calibration Error: {report['calibration_error']:.4f}")
    
    # Plot evaluation curves
    evaluator.plot_confusion_matrices(y_true, y_pred)
    evaluator.plot_roc_curves(y_true, y_proba)
    evaluator.plot_calibration_curves(y_true, y_proba)