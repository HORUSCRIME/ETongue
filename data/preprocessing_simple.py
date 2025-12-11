import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

class SimpleSpectralPreprocessor:
    def __init__(self, wavelength_range=(350, 2500)):
        self.wl_min, self.wl_max = wavelength_range
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=0.95)  # Reduced components for stability
        
    def remove_outliers(self, spectra, threshold=3.0):
        """Simple outlier detection using z-score"""
        # Calculate z-scores for each spectrum
        mean_intensities = np.mean(spectra, axis=1)
        z_scores = np.abs((mean_intensities - np.mean(mean_intensities)) / np.std(mean_intensities))
        
        # Keep samples with z-score < threshold
        valid_mask = z_scores < threshold
        return spectra[valid_mask], valid_mask
    
    def normalize_spectra(self, spectra):
        """Simple normalization"""
        normalized = np.zeros_like(spectra)
        for i, spectrum in enumerate(spectra):
            # Min-max normalization
            min_val = np.min(spectrum)
            max_val = np.max(spectrum)
            if max_val > min_val:
                normalized[i] = (spectrum - min_val) / (max_val - min_val)
            else:
                normalized[i] = spectrum
        return normalized
    
    def fit_transform(self, spectra, wavelengths=None):
        """Simple preprocessing pipeline"""
        print(f"Input shape: {spectra.shape}")
        
        # Remove outliers
        spectra_clean, valid_mask = self.remove_outliers(spectra)
        print(f"After outlier removal: {spectra_clean.shape}")
        
        if len(spectra_clean) == 0:
            print("Warning: All samples removed as outliers, using original data")
            spectra_clean = spectra
            valid_mask = np.ones(len(spectra), dtype=bool)
        
        # Normalize
        spectra_norm = self.normalize_spectra(spectra_clean)
        
        # Scale features
        spectra_scaled = self.scaler.fit_transform(spectra_norm)
        
        # PCA (optional, can be skipped for small datasets)
        if spectra_scaled.shape[0] > 50:  # Only apply PCA if enough samples
            spectra_pca = self.pca.fit_transform(spectra_scaled)
            print(f"After PCA: {spectra_pca.shape}")
            return spectra_pca, valid_mask
        else:
            print(f"Skipping PCA, final shape: {spectra_scaled.shape}")
            return spectra_scaled, valid_mask
    
    def transform(self, spectra, wavelengths=None):
        """Transform new data"""
        spectra_norm = self.normalize_spectra(spectra)
        spectra_scaled = self.scaler.transform(spectra_norm)
        
        if hasattr(self.pca, 'components_'):
            return self.pca.transform(spectra_scaled)
        else:
            return spectra_scaled