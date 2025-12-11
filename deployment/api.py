from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
import torch
import numpy as np
import pandas as pd
from typing import List, Dict, Optional
import joblib
import time
import logging
from datetime import datetime
import asyncio
from contextlib import asynccontextmanager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model storage
models = {}
preprocessor = None
drift_detector = None

class SpectralInput(BaseModel):
    spectrum: List[float] = Field(..., min_items=2150, max_items=2150)
    metadata: Optional[Dict] = Field(default_factory=dict)
    sample_id: Optional[str] = None
    timestamp: Optional[datetime] = None

class TastePrediction(BaseModel):
    tastes: Dict[str, float]
    confidence: float
    processing_time_ms: float
    model_version: str
    sample_id: Optional[str]
    timestamp: datetime
    drift_score: Optional[float] = None

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    uptime_seconds: float
    memory_usage_mb: float
    gpu_available: bool

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Loading models and preprocessor...")
    await load_models()
    logger.info("API startup complete")
    yield
    # Shutdown
    logger.info("API shutdown")

app = FastAPI(
    title="E-Tongue Taste Prediction API",
    description="High-performance taste prediction from spectral data",
    version="1.0.0",
    lifespan=lifespan
)

async def load_models():
    """Load all models and preprocessor"""
    global models, preprocessor, drift_detector
    
    try:
        # Load CNN model
        from models.spectral_cnn import SpectralCNN
        cnn_model = SpectralCNN(input_length=2150, num_classes=8)
        cnn_model.load_state_dict(torch.load('models/best_cnn_model.pth', map_location='cpu'))
        cnn_model.eval()
        models['cnn'] = cnn_model
        
        # Load ensemble model
        ensemble_model = joblib.load('models/ensemble_model.pkl')
        models['ensemble'] = ensemble_model
        
        # Load preprocessor
        from data.preprocessing import SpectralPreprocessor
        preprocessor = joblib.load('models/preprocessor.pkl')
        
        # Load drift detector
        drift_detector = joblib.load('models/drift_detector.pkl')
        
        logger.info("All models loaded successfully")
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        raise

class TastePredictor:
    def __init__(self):
        self.taste_labels = ['sweet', 'salty', 'sour', 'bitter', 'umami', 'astringent', 'bland', 'mixed']
        self.model_version = "1.0.0"
        self.prediction_cache = {}
        self.cache_size_limit = 1000
    
    def preprocess_spectrum(self, spectrum: np.ndarray) -> np.ndarray:
        """Preprocess raw spectrum"""
        try:
            # Reshape for preprocessing
            spectrum_2d = spectrum.reshape(1, -1)
            
            # Apply preprocessing pipeline
            processed = preprocessor.transform(spectrum_2d)
            
            return processed
            
        except Exception as e:
            logger.error(f"Preprocessing error: {e}")
            raise HTTPException(status_code=400, detail=f"Preprocessing failed: {e}")
    
    def predict_cnn(self, spectrum: np.ndarray) -> np.ndarray:
        """CNN model prediction"""
        try:
            # Convert to tensor
            spectrum_tensor = torch.FloatTensor(spectrum).unsqueeze(0).unsqueeze(0)
            
            with torch.no_grad():
                logits = models['cnn'](spectrum_tensor)
                probabilities = torch.sigmoid(logits).numpy().flatten()
            
            return probabilities
            
        except Exception as e:
            logger.error(f"CNN prediction error: {e}")
            raise HTTPException(status_code=500, detail=f"CNN prediction failed: {e}")
    
    def predict_ensemble(self, processed_spectrum: np.ndarray, raw_spectrum: np.ndarray) -> np.ndarray:
        """Ensemble model prediction"""
        try:
            probabilities = models['ensemble'].predict_proba(processed_spectrum, raw_spectrum)
            return probabilities.flatten()
            
        except Exception as e:
            logger.error(f"Ensemble prediction error: {e}")
            # Fallback to CNN only
            return self.predict_cnn(raw_spectrum)
    
    def detect_drift(self, spectrum: np.ndarray) -> float:
        """Detect distribution drift"""
        try:
            if drift_detector is not None:
                drift_score = drift_detector.score_samples(spectrum.reshape(1, -1))[0]
                return float(drift_score)
            return 0.0
        except Exception as e:
            logger.warning(f"Drift detection failed: {e}")
            return 0.0
    
    def calculate_confidence(self, probabilities: np.ndarray) -> float:
        """Calculate prediction confidence"""
        # Use entropy-based confidence
        entropy = -np.sum(probabilities * np.log(probabilities + 1e-8))
        max_entropy = np.log(len(probabilities))
        confidence = 1.0 - (entropy / max_entropy)
        return float(confidence)
    
    def cache_prediction(self, spectrum_hash: str, prediction: Dict):
        """Cache prediction result"""
        if len(self.prediction_cache) >= self.cache_size_limit:
            # Remove oldest entry
            oldest_key = next(iter(self.prediction_cache))
            del self.prediction_cache[oldest_key]
        
        self.prediction_cache[spectrum_hash] = prediction
    
    def get_cached_prediction(self, spectrum_hash: str) -> Optional[Dict]:
        """Get cached prediction if available"""
        return self.prediction_cache.get(spectrum_hash)
    
    async def predict(self, spectral_input: SpectralInput) -> TastePrediction:
        """Main prediction function"""
        start_time = time.time()
        
        # Convert input to numpy array
        spectrum = np.array(spectral_input.spectrum)
        
        # Validate spectrum length
        if len(spectrum) != 2150:
            raise HTTPException(status_code=400, detail="Spectrum must have exactly 2150 data points")
        
        # Check cache
        spectrum_hash = str(hash(spectrum.tobytes()))
        cached_result = self.get_cached_prediction(spectrum_hash)
        if cached_result:
            logger.info("Returning cached prediction")
            return TastePrediction(**cached_result)
        
        try:
            # Preprocess spectrum
            processed_spectrum = self.preprocess_spectrum(spectrum)
            
            # Make prediction using ensemble
            probabilities = self.predict_ensemble(processed_spectrum, spectrum)
            
            # Calculate confidence
            confidence = self.calculate_confidence(probabilities)
            
            # Detect drift
            drift_score = self.detect_drift(spectrum)
            
            # Create taste dictionary
            tastes = {label: float(prob) for label, prob in zip(self.taste_labels, probabilities)}
            
            # Calculate processing time
            processing_time = (time.time() - start_time) * 1000
            
            # Create prediction result
            prediction = TastePrediction(
                tastes=tastes,
                confidence=confidence,
                processing_time_ms=processing_time,
                model_version=self.model_version,
                sample_id=spectral_input.sample_id,
                timestamp=datetime.now(),
                drift_score=drift_score
            )
            
            # Cache result
            self.cache_prediction(spectrum_hash, prediction.dict())
            
            # Log prediction
            logger.info(f"Prediction completed in {processing_time:.2f}ms, confidence: {confidence:.3f}")
            
            return prediction
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

# Initialize predictor
predictor = TastePredictor()

@app.post("/predict", response_model=TastePrediction)
async def predict_taste(spectral_input: SpectralInput):
    """Predict taste from spectral data"""
    return await predictor.predict(spectral_input)

@app.post("/predict/batch")
async def predict_batch(spectral_inputs: List[SpectralInput]):
    """Batch prediction for multiple spectra"""
    predictions = []
    
    # Process in parallel
    tasks = [predictor.predict(input_data) for input_data in spectral_inputs]
    predictions = await asyncio.gather(*tasks)
    
    return {"predictions": predictions, "count": len(predictions)}

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    import psutil
    import os
    
    # Get system info
    process = psutil.Process(os.getpid())
    memory_usage = process.memory_info().rss / 1024 / 1024  # MB
    
    return HealthResponse(
        status="healthy" if models else "unhealthy",
        model_loaded=bool(models),
        uptime_seconds=time.time() - app.state.start_time if hasattr(app.state, 'start_time') else 0,
        memory_usage_mb=memory_usage,
        gpu_available=torch.cuda.is_available()
    )

@app.get("/models/info")
async def model_info():
    """Get information about loaded models"""
    info = {
        "loaded_models": list(models.keys()),
        "model_version": predictor.model_version,
        "taste_labels": predictor.taste_labels,
        "input_length": 2150,
        "cache_size": len(predictor.prediction_cache)
    }
    return info

@app.post("/models/reload")
async def reload_models():
    """Reload all models"""
    try:
        await load_models()
        return {"status": "success", "message": "Models reloaded successfully"}
    except Exception as e:
        logger.error(f"Model reload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Model reload failed: {e}")

@app.delete("/cache/clear")
async def clear_cache():
    """Clear prediction cache"""
    predictor.prediction_cache.clear()
    return {"status": "success", "message": "Cache cleared"}

@app.get("/metrics")
async def get_metrics():
    """Get API metrics"""
    return {
        "cache_hit_rate": len(predictor.prediction_cache) / max(1, predictor.cache_size_limit),
        "cache_size": len(predictor.prediction_cache),
        "models_loaded": len(models),
        "memory_usage_mb": psutil.Process().memory_info().rss / 1024 / 1024
    }

# Startup event
@app.on_event("startup")
async def startup_event():
    app.state.start_time = time.time()
    logger.info("E-Tongue API started successfully")

# Example usage and testing
if __name__ == "__main__":
    import uvicorn
    
    # Run the API
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        log_level="info"
    )