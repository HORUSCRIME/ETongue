import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SpectralAttention(nn.Module):
    def __init__(self, in_channels, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        
        self.query = nn.Linear(in_channels, in_channels)
        self.key = nn.Linear(in_channels, in_channels)
        self.value = nn.Linear(in_channels, in_channels)
        self.out_proj = nn.Linear(in_channels, in_channels)
        
    def forward(self, x):
        B, C, L = x.shape
        x = x.transpose(1, 2)  # [B, L, C]
        
        q = self.query(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, L, C)
        out = self.out_proj(out)
        
        return out.transpose(1, 2)  # [B, C, L]

class SpectralCNN(nn.Module):
    def __init__(self, input_length=2150, num_classes=8, dropout_rate=0.3):
        super().__init__()
        
        # Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=11, stride=2, padding=5),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv1d(256, 512, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Attention mechanism
        self.attention = SpectralAttention(512, num_heads=8)
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        # Input: [batch, 1, length]
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        # Apply attention
        x = self.attention(x)
        
        # Global pooling
        x = self.global_pool(x)
        x = x.squeeze(-1)  # [batch, 512]
        
        # Classification
        x = self.classifier(x)
        
        return x

class SpectralTransformer(nn.Module):
    def __init__(self, input_length=2150, num_classes=8, d_model=256, nhead=8, num_layers=6):
        super().__init__()
        
        # Input projection
        self.input_proj = nn.Linear(1, d_model)
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, input_length, d_model))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        # Input: [batch, 1, length] -> [batch, length, 1]
        x = x.transpose(1, 2)
        
        # Project to model dimension
        x = self.input_proj(x)  # [batch, length, d_model]
        
        # Add positional encoding
        x = x + self.pos_encoding
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Global average pooling
        x = x.mean(dim=1)  # [batch, d_model]
        
        # Classification
        x = self.classifier(x)
        
        return x

class EnsembleModel(nn.Module):
    def __init__(self, models, weights=None):
        super().__init__()
        self.models = nn.ModuleList(models)
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        self.register_buffer('weights', torch.tensor(weights))
        
    def forward(self, x):
        outputs = []
        for model in self.models:
            outputs.append(model(x))
        
        # Weighted ensemble
        ensemble_output = sum(w * out for w, out in zip(self.weights, outputs))
        return ensemble_output

def create_model(model_type='cnn', **kwargs):
    """Factory function to create models"""
    if model_type == 'cnn':
        return SpectralCNN(**kwargs)
    elif model_type == 'transformer':
        return SpectralTransformer(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

# Model compression utilities
def prune_model(model, pruning_ratio=0.3):
    """Structured pruning for CNN layers"""
    import torch.nn.utils.prune as prune
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv1d):
            prune.ln_structured(module, name='weight', amount=pruning_ratio, n=2, dim=0)
    
    return model

def quantize_model(model):
    """Post-training quantization"""
    model.eval()
    quantized_model = torch.quantization.quantize_dynamic(
        model, {nn.Linear, nn.Conv1d}, dtype=torch.qint8
    )
    return quantized_model