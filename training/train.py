import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class TasteDataset(torch.utils.data.Dataset):
    def __init__(self, spectra, labels, augment=False, augmentation_fn=None):
        self.spectra = torch.FloatTensor(spectra)
        self.labels = torch.FloatTensor(labels)
        self.augment = augment
        self.augmentation_fn = augmentation_fn
        
    def __len__(self):
        return len(self.spectra)
    
    def __getitem__(self, idx):
        spectrum = self.spectra[idx]
        label = self.labels[idx]
        
        if self.augment and self.augmentation_fn:
            spectrum = self.augmentation_fn(spectrum.unsqueeze(0)).squeeze(0)
        
        return spectrum.unsqueeze(0), label  # Add channel dimension

class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights:
                    model.load_state_dict(self.best_weights)
                return True
        else:
            self.best_score = score
            self.counter = 0
            self.save_checkpoint(model)
        return False
    
    def save_checkpoint(self, model):
        self.best_weights = model.state_dict().copy()

class TasteTrainer:
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.history = {'train_loss': [], 'val_loss': [], 'val_f1': [], 'val_acc': []}
        
        # Class weights for imbalanced data
        self.pos_weights = torch.tensor([2.1, 1.8, 1.9, 2.0, 2.5, 2.3, 1.2, 1.5]).to(device)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weights)
        
    def train_epoch(self, train_loader, optimizer):
        self.model.train()
        total_loss = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            total_loss += loss.item()
            
        return total_loss / len(train_loader)
    
    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                total_loss += loss.item()
                
                # Convert to probabilities and predictions
                probs = torch.sigmoid(output)
                preds = (probs > 0.5).float()
                
                all_preds.append(preds.cpu().numpy())
                all_targets.append(target.cpu().numpy())
        
        all_preds = np.vstack(all_preds)
        all_targets = np.vstack(all_targets)
        
        # Calculate metrics
        val_loss = total_loss / len(val_loader)
        val_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
        val_acc = accuracy_score(all_targets, all_preds)
        
        return val_loss, val_f1, val_acc, all_preds, all_targets
    
    def train(self, train_loader, val_loader, epochs=200, lr=1e-3, weight_decay=1e-4):
        # Optimizer with AdamW
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )
        
        # Early stopping
        early_stopping = EarlyStopping(patience=15, min_delta=0.001)
        
        best_f1 = 0
        
        for epoch in range(epochs):
            # Training
            train_loss = self.train_epoch(train_loader, optimizer)
            
            # Validation
            val_loss, val_f1, val_acc, _, _ = self.validate(val_loader)
            
            # Update learning rate
            scheduler.step()
            
            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_f1'].append(val_f1)
            self.history['val_acc'].append(val_acc)
            
            # Print progress
            if epoch % 10 == 0:
                print(f'Epoch {epoch:3d}: Train Loss: {train_loss:.4f}, '
                      f'Val Loss: {val_loss:.4f}, Val F1: {val_f1:.4f}, Val Acc: {val_acc:.4f}')
            
            # Save best model
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(self.model.state_dict(), 'best_model.pth')
            
            # Early stopping
            if early_stopping(val_f1, self.model):
                print(f'Early stopping at epoch {epoch}')
                break
        
        print(f'Training completed. Best F1: {best_f1:.4f}')
        return self.history
    
    def plot_training_history(self):
        """Plot training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Loss curves
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].legend()
        
        # F1 score
        axes[0, 1].plot(self.history['val_f1'])
        axes[0, 1].set_title('Validation F1 Score')
        
        # Accuracy
        axes[1, 0].plot(self.history['val_acc'])
        axes[1, 0].set_title('Validation Accuracy')
        
        # Learning rate
        axes[1, 1].plot([0])  # Placeholder
        axes[1, 1].set_title('Learning Rate Schedule')
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

def cross_validate_model(model_class, X, y, cv_folds=5, **model_kwargs):
    """Cross-validation for model selection"""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Convert multi-label to single label for stratification
    y_single = np.argmax(y, axis=1)
    
    cv_scores = {'f1': [], 'accuracy': [], 'auc': []}
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_single)):
        print(f'Fold {fold + 1}/{cv_folds}')
        
        # Split data
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Create datasets and loaders
        train_dataset = TasteDataset(X_train, y_train)
        val_dataset = TasteDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        # Initialize model
        model = model_class(**model_kwargs)
        trainer = TasteTrainer(model)
        
        # Train
        trainer.train(train_loader, val_loader, epochs=50)
        
        # Evaluate
        _, val_f1, val_acc, preds, targets = trainer.validate(val_loader)
        
        # Calculate AUC for each class
        auc_scores = []
        for i in range(y.shape[1]):
            if len(np.unique(targets[:, i])) > 1:
                auc = roc_auc_score(targets[:, i], preds[:, i])
                auc_scores.append(auc)
        
        cv_scores['f1'].append(val_f1)
        cv_scores['accuracy'].append(val_acc)
        cv_scores['auc'].append(np.mean(auc_scores))
    
    # Print results
    for metric, scores in cv_scores.items():
        print(f'{metric.upper()}: {np.mean(scores):.4f} ± {np.std(scores):.4f}')
    
    return cv_scores

def hyperparameter_optimization(model_class, X, y, param_grid, n_trials=50):
    """Bayesian hyperparameter optimization using Optuna"""
    import optuna
    
    def objective(trial):
        # Sample hyperparameters
        params = {}
        for param, values in param_grid.items():
            if isinstance(values, list):
                params[param] = trial.suggest_categorical(param, values)
            elif isinstance(values, tuple) and len(values) == 2:
                if isinstance(values[0], int):
                    params[param] = trial.suggest_int(param, values[0], values[1])
                else:
                    params[param] = trial.suggest_float(param, values[0], values[1])
        
        # Cross-validation
        cv_scores = cross_validate_model(model_class, X, y, cv_folds=3, **params)
        return np.mean(cv_scores['f1'])
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)
    
    print(f'Best F1: {study.best_value:.4f}')
    print(f'Best params: {study.best_params}')
    
    return study.best_params

if __name__ == "__main__":
    # Example usage
    from models.spectral_cnn import SpectralCNN
    
    # Load your data here
    # X, y = load_spectral_data()
    
    # Example with dummy data
    X = np.random.randn(1000, 2150)
    y = np.random.randint(0, 2, (1000, 8)).astype(float)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=np.argmax(y, axis=1)
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=np.argmax(y_train, axis=1)
    )
    
    # Create datasets
    train_dataset = TasteDataset(X_train, y_train, augment=True)
    val_dataset = TasteDataset(X_val, y_val)
    test_dataset = TasteDataset(X_test, y_test)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Initialize model and trainer
    model = SpectralCNN(input_length=2150, num_classes=8)
    trainer = TasteTrainer(model)
    
    # Train model
    history = trainer.train(train_loader, val_loader, epochs=200)
    
    # Plot training history
    trainer.plot_training_history()
    
    # Final evaluation
    test_loss, test_f1, test_acc, test_preds, test_targets = trainer.validate(test_loader)
    print(f'Test Results - F1: {test_f1:.4f}, Accuracy: {test_acc:.4f}')