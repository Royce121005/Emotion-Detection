# 🎭 Emotion Detection Web Application

A full-stack web application that detects emotions from text input using a fine-tuned BERT model. Built with React.js frontend and FastAPI backend.

## Features

- **Real-time Emotion Detection**: Enter text and get instant emotion predictions
- **Confidence Scores**: See how confident the model is in its predictions
- **All Emotions Breakdown**: View probability scores for all emotion categories
- **Prediction History**: Keep track of previous predictions with timestamps
- **Responsive Design**: Beautiful, mobile-friendly interface
- **Visual Indicators**: Color-coded emotions with emojis

## Emotion Categories

The model can detect 28 different emotions:
- 😍 **Admiration** - Respect and appreciation
- 😄 **Amusement** - Entertainment and humor
- 😠 **Anger** - Frustration and irritation
- 😤 **Annoyance** - Mild irritation
- 👍 **Approval** - Agreement and support
- 🤗 **Caring** - Concern and affection
- 😕 **Confusion** - Uncertainty and bewilderment
- 🤔 **Curiosity** - Interest and inquisitiveness
- 😍 **Desire** - Wanting and longing
- 😞 **Disappointment** - Letdown and dissatisfaction
- 👎 **Disapproval** - Disagreement and criticism
- 🤢 **Disgust** - Revulsion and repulsion
- 😳 **Embarrassment** - Shame and awkwardness
- 🤩 **Excitement** - Enthusiasm and anticipation
- 😨 **Fear** - Anxiety and worry
- 🙏 **Gratitude** - Thankfulness and appreciation
- 😢 **Grief** - Deep sorrow and mourning
- 😊 **Joy** - Happiness and delight
- ❤️ **Love** - Affection and deep care
- 😰 **Nervousness** - Anxiety and unease
- 😌 **Optimism** - Positive outlook and hope
- 😎 **Pride** - Satisfaction and accomplishment
- 💡 **Realization** - Understanding and insight
- 😌 **Relief** - Comfort and reassurance
- 😔 **Remorse** - Guilt and regret
- 😢 **Sadness** - Sorrow and melancholy
- 😲 **Surprise** - Amazement and astonishment
- 😐 **Neutral** - No strong emotional response

## Project Structure

```
Emotion Detection/
├── backend/
│   └── main.py                 # FastAPI backend server
├── frontend/
│   ├── public/
│   │   └── index.html
│   ├── src/
│   │   ├── App.js             # Main React component
│   │   ├── App.css            # Styling
│   │   ├── index.js           # React entry point
│   │   └── index.css          # Global styles
│   └── package.json           # Frontend dependencies
├── GoEmotions/
│   ├── final_model/           # Option A: consolidated final model
│   │   ├── model.safetensors  # weights (preferred)
│   │   ├── config.json        # model config
│   │   ├── tokenizer.json     # tokenizer
│   │   └── ...
│   └── results/               # Option B: multiple checkpoints
├── requirements.txt           # Python dependencies
└── README.md
```

## Prerequisites

- Python 3.8 or higher
- Node.js 14 or higher
- npm or yarn

## Installation & Setup

### 1. Backend Setup (FastAPI)

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the FastAPI server:**
   ```bash
   cd backend
   python main.py
   ```
   
The API will be available at `http://localhost:8000`

Note: The backend now auto-resolves model files by preferring `GoEmotions/final_model/model.safetensors` and associated `config.json`/`tokenizer.json`. If `final_model` is incomplete, it falls back to the most complete checkpoint under `GoEmotions/results`.

3. **Verify the API is working:**
   - Visit `http://localhost:8000` for a health check
   - Visit `http://localhost:8000/docs` for interactive API documentation

### 2. Frontend Setup (React.js)

1. **Install Node.js dependencies:**
   ```bash
   cd frontend
   npm install
   ```

2. **Start the React development server:**
   ```bash
   npm start
   ```
   
   The app will open at `http://localhost:3000`

## Usage

1. **Start both servers:**
   - Backend: `http://localhost:8000`
   - Frontend: `http://localhost:3000`

2. **Use the application:**
   - Enter any text in the input box
   - Click "Detect Emotion" to get predictions
   - View the predicted emotion with confidence score
   - Check the history panel for previous predictions

## API Endpoints

### `GET /`
Health check endpoint

### `GET /health`
Detailed health status including model loading status

### `POST /predict`
Predict emotion from text input

**Request:**
```json
{
  "text": "I feel so happy today!"
}
```

**Response:**
```json
{
  "emotion": "Joy",
  "confidence": 0.95,
  "all_emotions": {
    "Sadness": 0.01,
    "Joy": 0.95,
    "Love": 0.02,
    "Anger": 0.01,
    "Fear": 0.005,
    "Surprise": 0.005
  }
}
```

## Troubleshooting

### Common Issues

1. **Model not loading:**
   - Ensure `GoEmotions/final_model/` contains `model.safetensors`, `config.json`, and tokenizer files; OR ensure `GoEmotions/results/<checkpoint>/` has these files
   - Check that the model files are not corrupted
   - Verify Python dependencies are installed correctly

2. **CORS errors:**
   - Make sure the backend is running on port 8000
   - Check that the frontend is making requests to `http://localhost:8000`

3. **Frontend not connecting to backend:**
   - Verify both servers are running
   - Check the browser console for error messages
   - Ensure no firewall is blocking the connection

### Performance Tips

- The model loads on first startup, which may take a few seconds
- Large text inputs are automatically truncated to 512 tokens
- The model runs on CPU by default; GPU acceleration can be added if needed

## Development

### Backend Development
- The FastAPI server supports hot reloading
- API documentation is available at `/docs`
- Logs are printed to console for debugging
- Weights loading uses safetensors directly; if only `config.json` is present without weights, the model will be randomly initialized (predictions will be meaningless). Ensure weights are present.

### Frontend Development
- React supports hot reloading
- The app automatically proxies API requests to the backend
- CSS uses modern flexbox and grid layouts

## Model Information

- **Architecture**: RoBERTa (Robustly Optimized BERT Pretraining Approach)
- **Task**: Sequence Classification (28 emotion classes)
- **Input**: Text up to 512 tokens
- **Output**: Emotion probabilities for 28 categories

## License

This project is for educational and demonstration purposes.

## Contributing

Feel free to submit issues and enhancement requests!
