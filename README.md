# SanketAI – Indian Sign Language Recognition and Translation

SanketAI is a browser-based Indian Sign Language (ISL) recognition and translation system that enables real-time communication between hearing-impaired individuals and the hearing community. The application performs sign recognition directly in the browser using computer vision and machine learning, eliminating the need for cloud-based inference.

## Features

- Real-time ISL recognition using a webcam
- Browser-based inference (no backend required)
- Live text generation from recognized signs
- Text-to-Speech (TTS) output
- ISL Dictionary mode
- Responsive UI for desktop and mobile
- Dark theme interface
- Adjustable confidence threshold and prediction settings
- Skeleton keypoint visualization

## Technologies Used

### Frontend
- React.js
- Vite
- JavaScript
- HTML5
- CSS

### Machine Learning
- MediaPipe Hands
- ONNX Runtime Web
- AttentionMLP Model

## System Architecture

The application performs all processing locally inside the browser.

```
Webcam
   │
   ▼
MediaPipe Hand Landmark Detection
   │
   ▼
Feature Extraction & Normalization
   │
   ▼
AttentionMLP Model (ONNX)
   │
   ▼
Prediction Stabilization
   │
   ▼
Generated Text
   │
   ▼
Text-to-Speech
```

## Project Structure

```
ISL-Web-Version/
│
├── public/
├── src/
│   ├── utils/
│   ├── App.jsx
│   ├── main.jsx
│   └── ...
│
├── package.json
├── vite.config.js
└── README.md
```

## Installation

Clone the repository

```bash
git clone https://github.com/yuvaraj4024/ISL-Web-Version.git
```

Go to the project directory

```bash
cd ISL-Web-Version
```

Install dependencies

```bash
npm install
```

Start the development server

```bash
npm run dev
```

Open

```
http://localhost:5173
```

## Usage

1. Open the application.
2. Allow camera permission.
3. Position your hand inside the camera frame.
4. Perform ISL gestures.
5. The recognized text is displayed in real time.
6. Use the **Fix Text** button for contextual correction.
7. Use the **Speak** button to hear the generated text.
8. Switch to **Dictionary Mode** to view ISL signs.

## Performance

- Real-time browser inference
- Low latency prediction
- Privacy-preserving local execution
- Responsive on desktop and mobile
- Optimized using MediaPipe landmarks and ONNX Runtime

## Privacy

All inference is performed locally in the user's browser.

- No images are uploaded
- No cloud processing
- No biometric data is stored
- Camera access requires user permission

## Future Improvements

- Dynamic sign recognition
- Sentence-level translation
- Mobile application
- Multilingual speech synthesis
- Larger ISL vocabulary
- Improved language correction

## Team

Final Year B.Tech Project

Department of Computer Science & Engineering

## License

This project is developed for educational and research purposes.