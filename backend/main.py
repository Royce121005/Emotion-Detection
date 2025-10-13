from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
import os
from typing import Dict
import logging
from safetensors.torch import load_file as load_safetensor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load model
    load_model()
    yield
    # Shutdown: nothing specific for now

app = FastAPI(title="Emotion Detection API", version="1.0.0", lifespan=lifespan)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Emotion labels will be loaded dynamically from config.id2label

# Global variables for model, tokenizer, and config
model = None
tokenizer = None
selected_config = None

class TextInput(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    emotion: str
    confidence: float
    all_emotions: Dict[str, float]

def _resolve_model_and_tokenizer_paths():
    """Resolve paths for weights and a list of candidate config/tokenizer dirs.

    Strategy:
    - Weights: prefer `GoEmotions/final_model/model.safetensors` if present.
    - Tokenizer/Config candidates: try `final_model` first if it contains config/tokenizer
      (or merges/vocab), then try checkpoints under `GoEmotions/results` in descending
      order by step. We'll attempt to load from these candidates in order.
    Returns: (weights_path, [candidate_dirs...])
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    final_model_dir = os.path.join(project_root, "GoEmotions", "final_model")
    results_dir = os.path.join(project_root, "GoEmotions", "results")

    weights_path = None
    if os.path.isdir(final_model_dir):
        candidate = os.path.join(final_model_dir, "model.safetensors")
        if os.path.isfile(candidate):
            weights_path = candidate

    # Determine candidate dirs that likely contain config/tokenizer
    def has_tokenizer_artifacts(path: str) -> bool:
        return any([
            os.path.isfile(os.path.join(path, "tokenizer.json")),
            os.path.isfile(os.path.join(path, "tokenizer_config.json")),
            # slow tokenizers
            os.path.isfile(os.path.join(path, "vocab.json")) or os.path.isfile(os.path.join(path, "merges.txt")),
        ]) and os.path.isfile(os.path.join(path, "config.json"))

    candidate_dirs = []
    if os.path.isdir(final_model_dir) and has_tokenizer_artifacts(final_model_dir):
        candidate_dirs.append(final_model_dir)

    if os.path.isdir(results_dir):
        subdirs = [
            os.path.join(results_dir, d) for d in os.listdir(results_dir)
            if os.path.isdir(os.path.join(results_dir, d))
        ]
        def sort_key(p: str):
            base = os.path.basename(p)
            try:
                return int(''.join(ch for ch in base if ch.isdigit()))
            except ValueError:
                return -1
        for ckpt_dir in sorted(subdirs, key=sort_key, reverse=True):
            if has_tokenizer_artifacts(ckpt_dir):
                candidate_dirs.append(ckpt_dir)

    if weights_path is None and not candidate_dirs:
        raise FileNotFoundError(
            "Could not locate model weights or config/tokenizer. Ensure GoEmotions/final_model or results contains the necessary files."
        )

    logger.info(
        f"Resolved paths -> weights: {weights_path or 'N/A'}, candidates: {candidate_dirs or 'N/A'}"
    )
    return weights_path, candidate_dirs


def load_model():
    """Load the pre-trained model and tokenizer"""
    global model, tokenizer, selected_config
    
    try:
        # Avoid memory-mapped loading of safetensors to reduce Windows paging file pressure
        # This environment flag makes safetensors use a non-mmap, slower path which uses less page file
        os.environ.setdefault("SAFETENSORS_FAST", "0")

        weights_path, candidate_dirs = _resolve_model_and_tokenizer_paths()

        last_error = None
        selected_dir = None
        selected_tokenizer = None
        selected_config = None

        for cand in candidate_dirs:
            try:
                logger.info(f"Attempting to load tokenizer (fast) from {cand}")
                tok = AutoTokenizer.from_pretrained(cand, local_files_only=True, use_fast=True)
                logger.info(f"Loaded fast tokenizer from {cand}")
            except Exception as e_fast:
                logger.warning(f"Fast tokenizer failed from {cand}: {e_fast}. Falling back to slow tokenizer...")
                try:
                    tok = AutoTokenizer.from_pretrained(cand, local_files_only=True, use_fast=False)
                    logger.info(f"Loaded slow tokenizer from {cand}")
                except Exception as e_slow:
                    last_error = e_slow
                    logger.warning(f"Slow tokenizer also failed from {cand}: {e_slow}. Trying next candidate...")
                    continue

            try:
                cfg = AutoConfig.from_pretrained(cand, local_files_only=True)
            except Exception as e_cfg:
                last_error = e_cfg
                logger.warning(f"Failed loading config from {cand}: {e_cfg}. Trying next candidate...")
                continue

            selected_dir = cand
            selected_tokenizer = tok
            selected_config = cfg
            break

        if selected_dir is None or selected_tokenizer is None or selected_config is None:
            raise RuntimeError(f"Could not load tokenizer/config from any candidate dirs. Last error: {last_error}")

        tokenizer = selected_tokenizer

        # Use the model's original config as-is (28 classes)
        logger.info(f"Using model config with {selected_config.num_labels} labels: {list(selected_config.id2label.values())}")

        logger.info("Instantiating model from selected config")
        model_instance = AutoModelForSequenceClassification.from_config(selected_config)

        if weights_path and os.path.isfile(weights_path):
            logger.info(f"Loading weights from {weights_path}")
            raw_state_dict = load_safetensor(weights_path)

            # Filter out classifier (or any mismatched) keys to avoid size mismatch
            model_state = model_instance.state_dict()
            filtered_state = {}
            dropped_keys = []
            for key, tensor in raw_state_dict.items():
                if key not in model_state:
                    dropped_keys.append(key)
                    continue
                if model_state[key].shape != tensor.shape:
                    dropped_keys.append(key)
                    continue
                filtered_state[key] = tensor

            missing, unexpected = model_instance.load_state_dict(filtered_state, strict=False)
            if dropped_keys:
                logger.warning(f"Dropped {len(dropped_keys)} mismatched keys (e.g., classifier head): {dropped_keys[:5]}{' ...' if len(dropped_keys) > 5 else ''}")
            if missing:
                logger.warning(f"Missing keys when loading weights: {missing}")
            if unexpected:
                logger.warning(f"Unexpected keys when loading weights: {unexpected}")
        else:
            logger.warning("No safetensors weights found; model will use randomly initialized weights.")

        model = model_instance
        
        # Set model to evaluation mode
        model.eval()
        
        logger.info("Model and tokenizer loaded successfully!")
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise e

# Lifespan handles startup/shutdown; legacy on_event removed

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "Emotion Detection API is running!"}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
async def predict_emotion(input_data: TextInput):
    """Predict emotion from text input"""
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Normalize and validate input
        clean_text = (input_data.text or "").strip()
        if not clean_text:
            raise HTTPException(status_code=400, detail="Text must not be empty")

        # Tokenize the input text
        inputs = tokenizer(
            clean_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )
        
        # Get predictions
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # Get the predicted class and confidence
        predicted_class = torch.argmax(predictions, dim=-1).item()
        confidence = predictions[0][predicted_class].item()
        
        # Debug: Check config structure
        logger.info(f"Config id2label type: {type(selected_config.id2label)}")
        logger.info(f"Config id2label keys: {list(selected_config.id2label.keys())[:5]}")
        logger.info(f"Predicted class: {predicted_class} (type: {type(predicted_class)})")
        
        # Get all emotion probabilities using dynamic labels from config
        all_emotions = {}
        for i, prob in enumerate(predictions[0]):
            # Try both string and int keys
            emotion_name = selected_config.id2label.get(str(i)) or selected_config.id2label.get(i, f"Label_{i}")
            all_emotions[emotion_name] = prob.item()
        
        # Get the predicted emotion from config
        predicted_emotion = selected_config.id2label.get(str(predicted_class)) or selected_config.id2label.get(predicted_class, f"Label_{predicted_class}")
        
        logger.info(f"Predicted emotion: {predicted_emotion} (confidence: {confidence:.4f})")
        
        return PredictionResponse(
            emotion=predicted_emotion,
            confidence=confidence,
            all_emotions=all_emotions
        )
        
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
