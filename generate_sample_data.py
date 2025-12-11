import numpy as np
import pandas as pd

def generate_sample_data():
    """Generate sample spectral data without scipy dependency"""
    
    n_samples = 1000
    n_wavelengths = 2150
    wavelengths = np.linspace(350, 2500, n_wavelengths)
    
    # Initialize data
    spectra = np.zeros((n_samples, n_wavelengths))
    labels = np.zeros((n_samples, 8))
    
    # Taste profiles
    taste_profiles = {
        0: {'peaks': [1450, 1900], 'intensity': 2.0},  # sweet
        1: {'peaks': [400, 800], 'intensity': 1.5},    # salty
        2: {'peaks': [1200, 1700], 'intensity': 1.8},  # sour
        3: {'peaks': [500, 1100], 'intensity': 1.2},   # bitter
        4: {'peaks': [600, 1300], 'intensity': 1.4},   # umami
        5: {'peaks': [700, 1500], 'intensity': 1.6},   # astringent
        6: {'peaks': [], 'intensity': 0.5},            # bland
        7: {'peaks': [800, 1400, 2000], 'intensity': 1.0}  # mixed
    }
    


    for i in range(n_samples):
        # Baseline spectrum
        spectrum = np.random.normal(1.0, 0.1, n_wavelengths)
        
        # Select tastes
        n_tastes = np.random.choice([1, 2, 3], p=[0.6, 0.3, 0.1])
        selected_tastes = np.random.choice(8, n_tastes, replace=False)
        
        for taste_idx in selected_tastes:
            labels[i, taste_idx] = 1
            profile = taste_profiles[taste_idx]
            
            # Add peaks
            for peak_wl in profile['peaks']:
                peak_idx = int((peak_wl - 350) / (2500 - 350) * n_wavelengths)
                if 0 <= peak_idx < n_wavelengths:
                    # Simple Gaussian-like peak
                    width = 50
                    for j in range(max(0, peak_idx - width), min(n_wavelengths, peak_idx + width)):
                        distance = abs(j - peak_idx)
                        spectrum[j] += profile['intensity'] * np.exp(-distance**2 / (2 * (width/3)**2))
        
        # Add noise
        spectrum += np.random.normal(0, 0.05, n_wavelengths)
        spectra[i] = spectrum
    
    # Create DataFrame
    columns = [f'{wl:.0f}nm' for wl in wavelengths]
    taste_names = ['sweet', 'salty', 'sour', 'bitter', 'umami', 'astringent', 'bland', 'mixed']
    
    df = pd.DataFrame(spectra, columns=columns)
    for i, taste in enumerate(taste_names):
        df[taste] = labels[:, i]
    
    # Save
    df.to_csv('data/sample_spectral_data.csv', index=False)
    print(f"Generated {n_samples} samples")
    print(f"Label distribution:\n{df[taste_names].sum()}")
    
    return df

if __name__ == "__main__":
    generate_sample_data()



