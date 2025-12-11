import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import shap
from captum.attr import IntegratedGradients, GradientShap, Saliency
import warnings
warnings.filterwarnings('ignore')

class SpectralExplainer:
    def __init__(self, model, preprocessor, wavelengths=None):
        self.model = model
        self.preprocessor = preprocessor
        if wavelengths is None:
            self.wavelengths = np.linspace(350, 2500, 2150)
        else:
            self.wavelengths = wavelengths
        
        self.taste_labels = ['sweet', 'salty', 'sour', 'bitter', 'umami', 'astringent', 'bland', 'mixed']
        
        # Initialize attribution methods
        self.integrated_gradients = IntegratedGradients(model)
        self.gradient_shap = GradientShap(model)
        self.saliency = Saliency(model)
    
    def compute_spectral_saliency(self, spectrum, target_class=None, method='integrated_gradients'):
        """Compute spectral saliency maps using various attribution methods"""
        self.model.eval()
        
        # Convert to tensor
        if isinstance(spectrum, np.ndarray):
            spectrum_tensor = torch.FloatTensor(spectrum).unsqueeze(0).unsqueeze(0)
        else:
            spectrum_tensor = spectrum
        
        spectrum_tensor.requires_grad_(True)
        
        # Get model prediction
        output = self.model(spectrum_tensor)
        
        if target_class is None:
            # Use the class with highest probability
            target_class = torch.argmax(torch.sigmoid(output), dim=1)
        
        attributions = {}
        
        if method == 'integrated_gradients':
            # Integrated Gradients
            baseline = torch.zeros_like(spectrum_tensor)
            for i, taste in enumerate(self.taste_labels):
                attr = self.integrated_gradients.attribute(
                    spectrum_tensor, baseline, target=i, n_steps=50
                )
                attributions[taste] = attr.squeeze().detach().numpy()
        
        elif method == 'gradient_shap':
            # Gradient SHAP
            baseline_dist = torch.randn(10, *spectrum_tensor.shape[1:]) * 0.1
            for i, taste in enumerate(self.taste_labels):
                attr = self.gradient_shap.attribute(
                    spectrum_tensor, baseline_dist, target=i, n_samples=50
                )
                attributions[taste] = attr.squeeze().detach().numpy()
        
        elif method == 'saliency':
            # Simple gradients
            for i, taste in enumerate(self.taste_labels):
                attr = self.saliency.attribute(spectrum_tensor, target=i)
                attributions[taste] = attr.squeeze().detach().numpy()
        
        return attributions
    
    def plot_spectral_attribution(self, spectrum, attributions, save_path=None):
        """Plot spectral attribution maps"""
        fig, axes = plt.subplots(2, 4, figsize=(20, 8))
        axes = axes.ravel()
        
        for i, (taste, attribution) in enumerate(attributions.items()):
            # Plot original spectrum
            ax = axes[i]
            ax2 = ax.twinx()
            
            # Spectrum
            ax.plot(self.wavelengths, spectrum.flatten(), 'b-', alpha=0.7, label='Spectrum')
            ax.set_ylabel('Intensity', color='b')
            ax.tick_params(axis='y', labelcolor='b')
            
            # Attribution
            ax2.fill_between(self.wavelengths, 0, attribution.flatten(), 
                           alpha=0.5, color='red', label='Attribution')
            ax2.set_ylabel('Attribution', color='r')
            ax2.tick_params(axis='y', labelcolor='r')
            
            ax.set_xlabel('Wavelength (nm)')
            ax.set_title(f'{taste.capitalize()} Attribution')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def identify_key_wavelengths(self, attributions, top_k=10):
        """Identify most important wavelengths for each taste"""
        key_wavelengths = {}
        
        for taste, attribution in attributions.items():
            # Get absolute attribution values
            abs_attr = np.abs(attribution.flatten())
            
            # Find top-k wavelengths
            top_indices = np.argsort(abs_attr)[-top_k:][::-1]
            top_wavelengths = self.wavelengths[top_indices]
            top_values = abs_attr[top_indices]
            
            key_wavelengths[taste] = {
                'wavelengths': top_wavelengths,
                'attributions': top_values,
                'indices': top_indices
            }
        
        return key_wavelengths
    
    def plot_key_wavelengths_heatmap(self, key_wavelengths_dict, save_path=None):
        """Plot heatmap of key wavelengths across tastes"""
        # Create matrix of wavelength importance
        all_wavelengths = set()
        for taste_data in key_wavelengths_dict.values():
            all_wavelengths.update(taste_data['wavelengths'])
        
        all_wavelengths = sorted(list(all_wavelengths))
        
        # Create importance matrix
        importance_matrix = np.zeros((len(self.taste_labels), len(all_wavelengths)))
        
        for i, taste in enumerate(self.taste_labels):
            if taste in key_wavelengths_dict:
                for wl, attr in zip(key_wavelengths_dict[taste]['wavelengths'], 
                                  key_wavelengths_dict[taste]['attributions']):
                    j = all_wavelengths.index(wl)
                    importance_matrix[i, j] = attr
        
        # Plot heatmap
        plt.figure(figsize=(15, 8))
        sns.heatmap(importance_matrix, 
                   xticklabels=[f'{wl:.0f}' for wl in all_wavelengths],
                   yticklabels=[taste.capitalize() for taste in self.taste_labels],
                   cmap='YlOrRd', annot=False, cbar_kws={'label': 'Attribution Magnitude'})
        
        plt.title('Key Wavelengths for Taste Prediction')
        plt.xlabel('Wavelength (nm)')
        plt.ylabel('Taste Category')
        plt.xticks(rotation=45)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

class SpectralClusterAnalyzer:
    def __init__(self, taste_labels=None):
        if taste_labels is None:
            self.taste_labels = ['sweet', 'salty', 'sour', 'bitter', 'umami', 'astringent', 'bland', 'mixed']
        else:
            self.taste_labels = taste_labels
    
    def perform_tsne_analysis(self, X, y, perplexity=30, n_iter=1000):
        """Perform t-SNE analysis of spectral data"""
        # Apply t-SNE
        tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter, random_state=42)
        X_tsne = tsne.fit_transform(X)
        
        return X_tsne
    
    def plot_tsne_clusters(self, X_tsne, y, save_path=None):
        """Plot t-SNE clusters colored by taste labels"""
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        
        for i, taste in enumerate(self.taste_labels):
            ax = axes[i]
            
            # Get samples with this taste
            taste_mask = y[:, i] == 1
            
            # Plot all samples in gray
            ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c='lightgray', alpha=0.5, s=10)
            
            # Highlight samples with this taste
            if np.any(taste_mask):
                ax.scatter(X_tsne[taste_mask, 0], X_tsne[taste_mask, 1], 
                          c='red', alpha=0.8, s=20, label=f'{taste.capitalize()}')
            
            ax.set_title(f'{taste.capitalize()} Distribution')
            ax.set_xlabel('t-SNE 1')
            ax.set_ylabel('t-SNE 2')
            ax.legend()
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_taste_confusion(self, X_tsne, y_true, y_pred):
        """Analyze taste confusion in embedding space"""
        # Find misclassified samples
        misclassified = (y_true != y_pred).any(axis=1)
        
        plt.figure(figsize=(12, 8))
        
        # Plot correctly classified samples
        correct_mask = ~misclassified
        plt.scatter(X_tsne[correct_mask, 0], X_tsne[correct_mask, 1], 
                   c='green', alpha=0.6, s=20, label='Correct')
        
        # Plot misclassified samples
        plt.scatter(X_tsne[misclassified, 0], X_tsne[misclassified, 1], 
                   c='red', alpha=0.8, s=30, label='Misclassified')
        
        plt.title('Classification Accuracy in t-SNE Space')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def cluster_analysis(self, X, n_clusters=8):
        """Perform clustering analysis"""
        # K-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(X)
        
        return cluster_labels, kmeans
    
    def analyze_cluster_taste_distribution(self, cluster_labels, y, save_path=None):
        """Analyze taste distribution within clusters"""
        n_clusters = len(np.unique(cluster_labels))
        
        # Calculate taste distribution per cluster
        cluster_taste_dist = np.zeros((n_clusters, len(self.taste_labels)))
        
        for cluster_id in range(n_clusters):
            cluster_mask = cluster_labels == cluster_id
            if np.any(cluster_mask):
                cluster_taste_dist[cluster_id] = y[cluster_mask].mean(axis=0)
        
        # Plot heatmap
        plt.figure(figsize=(10, 6))
        sns.heatmap(cluster_taste_dist.T, 
                   xticklabels=[f'Cluster {i}' for i in range(n_clusters)],
                   yticklabels=[taste.capitalize() for taste in self.taste_labels],
                   cmap='YlOrRd', annot=True, fmt='.2f', 
                   cbar_kws={'label': 'Average Taste Presence'})
        
        plt.title('Taste Distribution Across Spectral Clusters')
        plt.xlabel('Cluster')
        plt.ylabel('Taste Category')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return cluster_taste_dist

class SHAPExplainer:
    def __init__(self, model, background_data):
        self.model = model
        self.background_data = background_data
        self.taste_labels = ['sweet', 'salty', 'sour', 'bitter', 'umami', 'astringent', 'bland', 'mixed']
    
    def create_model_wrapper(self):
        """Create wrapper for SHAP compatibility"""
        def model_wrapper(x):
            self.model.eval()
            with torch.no_grad():
                x_tensor = torch.FloatTensor(x).unsqueeze(1)
                output = self.model(x_tensor)
                return torch.sigmoid(output).numpy()
        return model_wrapper
    
    def compute_shap_values(self, test_samples, max_evals=100):
        """Compute SHAP values for test samples"""
        model_wrapper = self.create_model_wrapper()
        
        # Create SHAP explainer
        explainer = shap.KernelExplainer(model_wrapper, self.background_data)
        
        # Compute SHAP values
        shap_values = explainer.shap_values(test_samples, nsamples=max_evals)
        
        return shap_values
    
    def plot_shap_summary(self, shap_values, test_samples, taste_idx=0, save_path=None):
        """Plot SHAP summary for specific taste"""
        wavelengths = np.linspace(350, 2500, 2150)
        
        plt.figure(figsize=(15, 8))
        
        # SHAP summary plot
        shap.summary_plot(shap_values[taste_idx], test_samples, 
                         feature_names=[f'{wl:.0f}nm' for wl in wavelengths[::50]],
                         show=False)
        
        plt.title(f'SHAP Summary - {self.taste_labels[taste_idx].capitalize()} Taste')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_shap_waterfall(self, shap_values, test_sample, sample_idx=0, taste_idx=0):
        """Plot SHAP waterfall for single prediction"""
        wavelengths = np.linspace(350, 2500, 2150)
        
        # Create explanation object
        explanation = shap.Explanation(
            values=shap_values[taste_idx][sample_idx],
            base_values=0,  # Assuming model outputs logits
            data=test_sample[sample_idx],
            feature_names=[f'{wl:.0f}nm' for wl in wavelengths[::50]]
        )
        
        shap.waterfall_plot(explanation, show=False)
        plt.title(f'SHAP Waterfall - {self.taste_labels[taste_idx].capitalize()} Taste')
        plt.show()

def comprehensive_explainability_analysis(model, preprocessor, X_test, y_test, y_pred, 
                                        sample_indices=None, save_dir=None):
    """Perform comprehensive explainability analysis"""
    
    if sample_indices is None:
        sample_indices = np.random.choice(len(X_test), 5, replace=False)
    
    # Initialize explainers
    explainer = SpectralExplainer(model, preprocessor)
    cluster_analyzer = SpectralClusterAnalyzer()
    
    results = {}
    
    print("=== SPECTRAL EXPLAINABILITY ANALYSIS ===")
    
    # 1. Spectral attribution analysis
    print("1. Computing spectral attributions...")
    for i, idx in enumerate(sample_indices):
        spectrum = X_test[idx:idx+1]
        
        # Compute attributions
        attributions = explainer.compute_spectral_saliency(spectrum, method='integrated_gradients')
        
        # Plot attributions
        explainer.plot_spectral_attribution(
            spectrum, attributions, 
            save_path=f'{save_dir}/attribution_sample_{i}.png' if save_dir else None
        )
        
        # Identify key wavelengths
        key_wavelengths = explainer.identify_key_wavelengths(attributions)
        results[f'sample_{i}_key_wavelengths'] = key_wavelengths
    
    # 2. t-SNE cluster analysis
    print("2. Performing t-SNE analysis...")
    X_tsne = cluster_analyzer.perform_tsne_analysis(X_test)
    
    # Plot t-SNE clusters
    cluster_analyzer.plot_tsne_clusters(
        X_tsne, y_test,
        save_path=f'{save_dir}/tsne_clusters.png' if save_dir else None
    )
    
    # Analyze confusion in embedding space
    cluster_analyzer.analyze_taste_confusion(X_tsne, y_test, y_pred)
    
    # 3. Clustering analysis
    print("3. Performing clustering analysis...")
    cluster_labels, kmeans_model = cluster_analyzer.cluster_analysis(X_test)
    
    cluster_taste_dist = cluster_analyzer.analyze_cluster_taste_distribution(
        cluster_labels, y_test,
        save_path=f'{save_dir}/cluster_taste_distribution.png' if save_dir else None
    )
    
    results['cluster_taste_distribution'] = cluster_taste_dist
    results['tsne_coordinates'] = X_tsne
    results['cluster_labels'] = cluster_labels
    
    print("Explainability analysis completed!")
    
    return results

if __name__ == "__main__":
    # Example usage with dummy data
    from models.spectral_cnn import SpectralCNN
    
    # Create dummy model and data
    model = SpectralCNN(input_length=2150, num_classes=8)
    X_test = np.random.randn(100, 2150)
    y_test = np.random.randint(0, 2, (100, 8))
    y_pred = np.random.randint(0, 2, (100, 8))
    
    # Run comprehensive analysis
    results = comprehensive_explainability_analysis(
        model, None, X_test, y_test, y_pred, 
        sample_indices=[0, 1, 2], save_dir=None
    )