import numpy as np
import pandas as pd
from scipy import signal, interpolate
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

class SpectralPreprocessor:
    def __init__(self, wavelength_range=(350, 2500), resolution=1.0):
        self.wl_min, self.wl_max = wavelength_range
        self.resolution = resolution
        self.n_points = int((self.wl_max - self.wl_min) / resolution) + 1
        self.standard_wavelengths = np.linspace(self.wl_min, self.wl_max, self.n_points)
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=0.995)
        self.baseline_params = {'lam': 1e6, 'p': 0.01}
        
    def align_wavelengths(self, spectra, wavelengths):
        """Cubic spline interpolation to standard wavelength grid"""
        aligned = np.zeros((spectra.shape[0], len(self.standard_wavelengths)))
        for i, spectrum in enumerate(spectra):
            f = interpolate.interp1d(wavelengths, spectrum, kind='cubic', 
                                   bounds_error=False, fill_value='extrapolate')
            aligned[i] = f(self.standard_wavelengths)
        return aligned
    
    def remove_outliers(self, spectra, threshold=3.0):
        """Mahalanobis distance outlier detection"""
        mean = np.mean(spectra, axis=0)
        cov = np.cov(spectra.T)
        cov_inv = np.linalg.pinv(cov)
        
        distances = []
        for spectrum in spectra:
            diff = spectrum - mean
            distance = np.sqrt(diff.T @ cov_inv @ diff)
            distances.append(distance)
        
        distances = np.array(distances)
        outliers = distances > threshold * np.std(distances)
        return spectra[~outliers], ~outliers
    
    def baseline_correction(self, spectrum):
        """Asymmetric Least Squares baseline correction"""
        L = len(spectrum)
        D = diags([1, -2, 1], [0, -1, -2], shape=(L, L-2))
        w = np.ones(L)
        
        for _ in range(10):
            W = diags(w, 0, shape=(L, L))
            Z = W + self.baseline_params['lam'] * D.dot(D.transpose())
            z = spsolve(Z, w * spectrum)
            w = self.baseline_params['p'] * (spectrum > z) + (1 - self.baseline_params['p']) * (spectrum < z)
        
        return spectrum - z
    
    def snv_normalize(self, spectra):
        """Standard Normal Variate normalization"""
        normalized = np.zeros_like(spectra)
        for i, spectrum in enumerate(spectra):
            normalized[i] = (spectrum - np.mean(spectrum)) / np.std(spectrum)
        return normalized
    
    def savgol_smooth(self, spectra, window=15, poly=3):
        """Savitzky-Golay smoothing"""
        return signal.savgol_filter(spectra, window, poly, axis=1)
    
    def compute_derivatives(self, spectra, gap=5):
        """1st and 2nd order derivatives"""
        first_deriv = np.gradient(spectra, axis=1)
        second_deriv = np.gradient(first_deriv, axis=1)
        return first_deriv, second_deriv
    
    def emsc_correction(self, spectra, reference=None):
        """Extended Multiplicative Scatter Correction"""
        if reference is None:
            reference = np.mean(spectra, axis=0)
        
        corrected = np.zeros_like(spectra)
        for i, spectrum in enumerate(spectra):
            X = np.column_stack([np.ones(len(reference)), reference])
            coeffs = np.linalg.lstsq(X, spectrum, rcond=None)[0]
            corrected[i] = (spectrum - coeffs[0]) / coeffs[1]
        
        return corrected
    
    def extract_regions(self, spectra, regions=[(400, 700), (1400, 1500), (1900, 2000)]):
        """Extract key spectral regions"""
        features = []
        for start, end in regions:
            start_idx = int((start - self.wl_min) / self.resolution)
            end_idx = int((end - self.wl_min) / self.resolution)
            region_data = spectra[:, start_idx:end_idx]
            features.append(region_data.mean(axis=1))
            features.append(region_data.std(axis=1))
        return np.column_stack(features)
    
    def fit_transform(self, spectra, wavelengths=None):
        """Complete preprocessing pipeline"""
        if wavelengths is not None:
            spectra = self.align_wavelengths(spectra, wavelengths)
        
        spectra, valid_mask = self.remove_outliers(spectra)
        spectra = self.emsc_correction(spectra)
        
        processed = np.zeros_like(spectra)
        for i, spectrum in enumerate(spectra):
            processed[i] = self.baseline_correction(spectrum)
        
        processed = self.snv_normalize(processed)
        processed = self.savgol_smooth(processed)
        
        first_deriv, second_deriv = self.compute_derivatives(processed)
        region_features = self.extract_regions(processed)
        
        all_features = np.column_stack([
            processed, first_deriv, second_deriv, region_features
        ])
        
        all_features = self.scaler.fit_transform(all_features)
        pca_features = self.pca.fit_transform(all_features)
        
        return pca_features, valid_mask
    
    def transform(self, spectra, wavelengths=None):
        """Transform new data using fitted parameters"""
        if wavelengths is not None:
            spectra = self.align_wavelengths(spectra, wavelengths)
        
        spectra = self.emsc_correction(spectra)
        
        processed = np.zeros_like(spectra)
        for i, spectrum in enumerate(spectra):
            processed[i] = self.baseline_correction(spectrum)
        
        processed = self.snv_normalize(processed)
        processed = self.savgol_smooth(processed)
        
        first_deriv, second_deriv = self.compute_derivatives(processed)
        region_features = self.extract_regions(processed)
        
        all_features = np.column_stack([
            processed, first_deriv, second_deriv, region_features
        ])
        
        all_features = self.scaler.transform(all_features)
        pca_features = self.pca.transform(all_features)
        
        return pca_features

class DataAugmentation:
    @staticmethod
    def add_noise(spectra, noise_level=0.001):
        """Add Gaussian noise"""
        noise = np.random.normal(0, noise_level, spectra.shape)
        return spectra + noise
    
    @staticmethod
    def wavelength_shift(spectra, max_shift=2):
        """Simulate wavelength calibration drift"""
        shift = np.random.randint(-max_shift, max_shift + 1)
        if shift == 0:
            return spectra
        
        shifted = np.zeros_like(spectra)
        if shift > 0:
            shifted[:, shift:] = spectra[:, :-shift]
        else:
            shifted[:, :shift] = spectra[:, -shift:]
        return shifted
    
    @staticmethod
    def intensity_scaling(spectra, scale_range=(0.95, 1.05)):
        """Random intensity scaling"""
        scale = np.random.uniform(*scale_range)
        return spectra * scale
    
    @staticmethod
    def baseline_drift(spectra, drift_amplitude=0.01):
        """Add baseline drift"""
        n_points = spectra.shape[1]
        drift = np.random.uniform(-drift_amplitude, drift_amplitude, n_points)
        drift = signal.savgol_filter(drift, 51, 3)
        return spectra + drift[np.newaxis, :]