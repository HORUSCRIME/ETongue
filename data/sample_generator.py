import numpy as np
import pandas as pd
from scipy import signal
import os

def generate_sample_data(n_samples=1000, save_path='sample_spectral_data.csv'):
    """Generate realistic sample spectral data for E-Tongue training"""
    
    # Wavelength range: 350-2500nm with 1nm resolution
    wavelengths = np.linspace(350, 2500, 2150)
    
    # Initialize arrays
    spectra = np.zeros((n_samples, len(wavelengths)))
    labels = np.zeros((n_samples, 8))  # 8 taste categories
    
    # Taste profiles with characteristic spectral signatures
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
    
    taste_names = list(taste_profiles.keys())
    
    for i in range(n_samples):
        # Random baseline spectrum
        baseline = np.random.normal(1.0, 0.1, len(wavelengths))
        spectrum = baseline.copy()
        
        # Randomly select 1-3 tastes per sample
        n_tastes = np.random.choice([1, 2, 3], p=[0.6, 0.3, 0.1])
        selected_tastes = np.random.choice(8, n_tastes, replace=False)
        
        for taste_idx in selected_tastes:
            taste_name = taste_names[taste_idx]
            profile = taste_profiles[taste_name]
            
            # Set label
            labels[i, taste_idx] = 1
            
            # Add spectral peaks
            for peak_wl in profile['peaks']:
                peak_idx = np.argmin(np.abs(wavelengths - peak_wl))
                width = profile['width']
                intensity = profile['intensity']
                
                # Create Gaussian peak
                peak_range = slice(max(0, peak_idx - width), min(len(wavelengths), peak_idx + width))
                x_range = np.arange(len(spectrum[peak_range]))
                center = width if peak_idx >= width else peak_idx
                
                if len(x_range) > 0:
                    gaussian = intensity * np.exp(-0.5 * ((x_range - center) / (width/3))**2)
                    spectrum[peak_range] += gaussian
        
        # Add realistic noise and artifacts
        spectrum += np.random.normal(0, 0.05, len(wavelengths))  # Gaussian noise
        
        # Add baseline drift
        drift = 0.1 * np.sin(2 * np.pi * wavelengths / 1000) * np.random.uniform(0.5, 1.5)
        spectrum += drift
        
        # Smooth spectrum (instrument response)
        spectrum = signal.savgol_filter(spectrum, 11, 3)
        
        spectra[i] = spectrum
    
    # Create DataFrame
    columns = [f'{wl:.0f}nm' for wl in wavelengths] + taste_names
    data = np.column_stack([spectra, labels])
    df = pd.DataFrame(data, columns=columns)
    
    # Add metadata
    df.insert(0, 'sample_id', [f'SAMPLE_{i:04d}' for i in range(n_samples)])
    df.insert(1, 'pH', np.random.uniform(3.0, 8.0, n_samples))
    df.insert(2, 'moisture_%', np.random.uniform(5.0, 15.0, n_samples))
    df.insert(3, 'temperature_C', np.random.normal(25.0, 1.0, n_samples))
    
    # Save to CSV
    df.to_csv(save_path, index=False)
    print(f"Generated {n_samples} samples saved to {save_path}")
    print(f"Data shape: {df.shape}")
    print(f"Label distribution:\n{df[taste_names].sum()}")
    
    return df

if __name__ == "__main__":
    # Generate sample datasets
    
    # Small dataset for quick testing
    generate_sample_data(n_samples=500, save_path='sample_data_small.csv')
    
    # Medium dataset for development
    generate_sample_data(n_samples=2000, save_path='sample_data_medium.csv')
    
    # Large dataset for full training
    generate_sample_data(n_samples=6400, save_path='sample_data_large.csv')