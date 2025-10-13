import React, { useState } from 'react';
import axios from 'axios';
import './App.css';
import { Bar, Pie } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  ArcElement,
  Tooltip,
  Legend,
} from 'chart.js';

ChartJS.register(CategoryScale, LinearScale, BarElement, ArcElement, Tooltip, Legend);

// API base URL
// - In development, `frontend/package.json` sets a proxy to http://localhost:8000,
//   so an empty base works. If `REACT_APP_API_BASE_URL` is set, we use it.
const API_BASE_URL = process.env.REACT_APP_API_BASE_URL || '';

// Emotion emoji mapping (extended for 28 emotions with unique emojis)
const emotionEmojis = {
  'admiration': '😍',
  'amusement': '😄',
  'anger': '😠',
  'annoyance': '😤',
  'approval': '👍',
  'caring': '🤗',
  'confusion': '😕',
  'curiosity': '🤔',
  'desire': '🥰',
  'disappointment': '😞',
  'disapproval': '👎',
  'disgust': '🤢',
  'embarrassment': '😳',
  'excitement': '🤩',
  'fear': '😨',
  'gratitude': '🙏',
  'grief': '😭',
  'joy': '😊',
  'love': '❤️',
  'nervousness': '😰',
  'optimism': '😌',
  'pride': '😎',
  'realization': '💡',
  'relief': '😮‍💨',
  'remorse': '😔',
  'sadness': '😢',
  'surprise': '😲',
  'neutral': '😐'
};

// Emotion color mapping (extended for 28 emotions with better contrast)
const emotionColors = {
  'admiration': '#FF6B6B',      // Coral red
  'amusement': '#FFD93D',       // Bright yellow
  'anger': '#E74C3C',          // Strong red
  'annoyance': '#FF8C42',       // Orange
  'approval': '#2ECC71',        // Green
  'caring': '#E91E63',          // Pink
  'confusion': '#95A5A6',      // Gray
  'curiosity': '#3498DB',       // Blue
  'desire': '#E74C3C',          // Red
  'disappointment': '#7F8C8D',  // Dark gray
  'disapproval': '#C0392B',     // Dark red
  'disgust': '#8E44AD',         // Purple
  'embarrassment': '#F39C12',   // Orange
  'excitement': '#F1C40F',      // Gold
  'fear': '#9B59B6',           // Purple
  'gratitude': '#27AE60',       // Green
  'grief': '#34495E',          // Dark blue-gray
  'joy': '#F39C12',            // Orange
  'love': '#E91E63',           // Pink
  'nervousness': '#8E44AD',     // Purple
  'optimism': '#2ECC71',        // Green
  'pride': '#F39C12',          // Orange
  'realization': '#3498DB',     // Blue
  'relief': '#27AE60',          // Green
  'remorse': '#7F8C8D',        // Gray
  'sadness': '#3498DB',         // Blue
  'surprise': '#F1C40F',        // Gold
  'neutral': '#95A5A6'          // Gray
};

function App() {
  const [text, setText] = useState('');
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);
  const [animatedConfidence, setAnimatedConfidence] = useState(0);
  const [isDarkMode, setIsDarkMode] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!text.trim()) return;

    setLoading(true);
    setError(null);

    try {
      const base = API_BASE_URL.replace(/\/$/, '');
      const response = await axios.post(`${base}/predict`, {
        text: text.trim()
      });

      const result = response.data;
      setPrediction(result);

      // Animate confidence to the latest value
      const target = Math.round(result.confidence * 1000) / 10; // one decimal
      setAnimatedConfidence(0);
      let startTs;
      const durationMs = 900;
      const step = (ts) => {
        if (!startTs) startTs = ts;
        const progress = Math.min((ts - startTs) / durationMs, 1);
        const eased = 1 - Math.pow(1 - progress, 3); // easeOutCubic
        setAnimatedConfidence(Number((eased * target).toFixed(1)));
        if (progress < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);

      // Add to history
      const newEntry = {
        id: Date.now(),
        text: text.trim(),
        emotion: result.emotion,
        confidence: result.confidence,
        timestamp: new Date().toLocaleTimeString()
      };
      setHistory(prev => [newEntry, ...prev.slice(0, 9)]); // Keep last 10 entries

    } catch (error) {
      setError('Failed to predict emotion. Please try again.');
      console.error('Prediction error:', error);
    } finally {
      setLoading(false);
    }
  };

  const clearHistory = () => {
    setHistory([]);
  };

  const toggleDarkMode = () => {
    setIsDarkMode(!isDarkMode);
  };

  return (
    <div className={`app ${isDarkMode ? 'dark-mode' : ''}`}>
      <div className="container">
        <header className="header">
          <div className="header-content">
            <div className="header-text">
              <h1>🎭 Emotion Detection</h1>
              <p>Enter text to detect emotions using AI</p>
            </div>
            <button 
              onClick={toggleDarkMode}
              className="dark-mode-toggle"
              title={isDarkMode ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
            >
              {isDarkMode ? '☀️' : '🌙'}
            </button>
          </div>
        </header>

        <div className="main-content">
          <div className="prediction-section">
            <form onSubmit={handleSubmit} className="prediction-form">
              <div className="input-group">
                <label htmlFor="text-input">Enter your text:</label>
                <textarea
                  id="text-input"
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  placeholder="Type your text here to detect emotions..."
                  rows="4"
                  disabled={loading}
                />
              </div>
              <button 
                type="submit" 
                disabled={loading || !text.trim()}
                className="submit-button"
              >
                {loading ? 'Analyzing...' : 'Detect Emotion'}
              </button>
            </form>

            {error && (
              <div className="error-message">
                {error}
              </div>
            )}

            {prediction && (
              <div className="prediction-result">
                <div className="main-prediction">
                  <div 
                    className="emotion-card"
                    style={{ borderColor: emotionColors[prediction.emotion] || '#666' }}
                  >
                    <div className="emotion-emoji">
                      {emotionEmojis[prediction.emotion] || '😐'}
                    </div>
                    <div className="emotion-details">
                      <h3 style={{ color: emotionColors[prediction.emotion] || '#666' }}>
                        {prediction.emotion}
                      </h3>
                      <p className="confidence">
                        Confidence Level: {animatedConfidence}%
                      </p>
                    </div>
                  </div>
                </div>

                {/* Charts section */}
                <div className="charts">
                  <h4>Emotion Probabilities</h4>
                  <div className="charts-grid">
                    <div className="chart-card">
                      <h5>Bar Chart</h5>
                      <Bar 
                        data={{
                          labels: Object.keys(prediction.all_emotions),
                          datasets: [
                            {
                              label: 'Probability %',
                              data: Object.values(prediction.all_emotions).map(v => v * 100),
                              backgroundColor: Object.keys(prediction.all_emotions).map(k => emotionColors[k] || '#95a5a6'),
                            },
                          ],
                        }}
                        options={{
                          responsive: true,
                          plugins: {
                            legend: { display: false },
                            tooltip: { callbacks: { label: ctx => `${ctx.parsed.y}%` } }
                          },
                          scales: {
                            y: { beginAtZero: true, max: 100, ticks: { callback: (v) => `${v}%` } }
                          }
                        }}
                      />
                    </div>
                    <div className="chart-card">
                      <h5>Pie Chart</h5>
                      <Pie 
                        data={{
                          labels: Object.keys(prediction.all_emotions),
                          datasets: [
                            {
                              data: Object.values(prediction.all_emotions).map(v => v * 100),
                              backgroundColor: Object.keys(prediction.all_emotions).map(k => emotionColors[k] || '#95a5a6'),
                              borderWidth: 1,
                            },
                          ],
                        }}
                        options={{
                          plugins: {
                            legend: { position: 'bottom' },
                            tooltip: { callbacks: { label: (ctx) => `${ctx.label}: ${ctx.parsed}%` } }
                          }
                        }}
                      />
                    </div>
                  </div>
                </div>

                {/* Custom horizontal bars (sorted) */}
                <div className="all-emotions">
                  <h4>All Emotions (Bars)</h4>
                  <div className="emotion-bars">
                    {Object.entries(prediction.all_emotions)
                      .sort(([, a], [, b]) => b - a)
                      .map(([emotion, confidence]) => (
                        <div key={emotion} className="emotion-bar">
                          <div className="emotion-label">
                            <span className="emotion-emoji-small">
                              {emotionEmojis[emotion] || '😐'}
                            </span>
                            <span style={{ color: emotionColors[emotion] || '#95a5a6' }}>
                              {emotion}
                            </span>
                          </div>
                          <div className="bar-container">
                            <div
                              className="bar-fill"
                              style={{
                                width: `${(confidence * 100).toFixed(2)}%`,
                                backgroundColor: emotionColors[emotion] || '#95a5a6',
                              }}
                            />
                            <span className="bar-percentage">
                              {(confidence * 100).toFixed(1)}%
                            </span>
                          </div>
                        </div>
                      ))}
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="history-section">
            <div className="history-header">
              <h3>Recent Predictions</h3>
              {history.length > 0 && (
                <button onClick={clearHistory} className="clear-button">
                  Clear
                </button>
              )}
            </div>
            <div className="history-list">
              {history.length === 0 ? (
                <p className="no-history">No predictions yet</p>
              ) : (
                history.map((entry) => (
                  <div key={entry.id} className="history-item">
                    <div className="history-text">{entry.text}</div>
                    <div className="history-result">
                      <span 
                        className="history-emotion"
                        style={{ color: emotionColors[entry.emotion] || '#666' }}
                      >
                        {emotionEmojis[entry.emotion] || '😐'} {entry.emotion}
                      </span>
                      <span className="history-confidence">
                        {(entry.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="history-time">{entry.timestamp}</div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
