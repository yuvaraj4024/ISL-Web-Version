import React, { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import {
  Camera,
  Volume2,
  Trash2,
  FlipHorizontal,
  Settings,
  Type,
  Video,
  Mic,
  Moon,
  Sun,
  MicOff,
  Play,
  Pause,
} from "lucide-react";
import { LandmarkExtractor } from "./utils/Extractor";
import { InferenceEngine } from "./utils/Inference";

const CHAR_MAP = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

export default function App() {
  // Navigation & UI State
  const [activeTab, setActiveTab] = useState("sign-to-text");
  const [showSettings, setShowSettings] = useState(false);
  const [isDarkMode, setIsDarkMode] = useState(true);

  // Pipeline Parameters State
  const [confThreshold, setConfThreshold] = useState(0.8);
  const [historySize, setHistorySize] = useState(60);
  const [maxMissingFrames, setMaxMissingFrames] = useState(30);
  const [drawLandmarksState, setDrawLandmarksState] = useState(true);

  // Vision Pipeline State
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [status, setStatus] = useState("INITIALIZING...");
  const [facingMode, setFacingMode] = useState("user");
  const [prediction, setPrediction] = useState({ label: "-", confidence: 0 });
  const [generatedText, setGeneratedText] = useState("");

  // Text-to-Sign & Speech-to-Text State
  const [inputText, setInputText] = useState("");
  const [spriteChar, setSpriteChar] = useState("A");
  const [isListening, setIsListening] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);

  // Refs for logic
  const extractorRef = useRef(new LandmarkExtractor());
  const inferenceRef = useRef(new InferenceEngine());
  const handLandmarkerRef = useRef(null);
  const recognitionRef = useRef(null);
  const requestRef = useRef(null);
  const lastVideoTimeRef = useRef(-1);
  const settingsRef = useRef({
    confThreshold,
    historySize,
    maxMissingFrames,
    drawLandmarks: drawLandmarksState,
  });

  // Sync settings parameters loop
  useEffect(() => {
    settingsRef.current = {
      confThreshold,
      historySize,
      maxMissingFrames,
      drawLandmarks: drawLandmarksState,
    };
  }, [confThreshold, historySize, maxMissingFrames, drawLandmarksState]);

  // Initial Pipeline Loading & Speech Engine Setup
  useEffect(() => {
    const initPipeline = async () => {
      try {
        const engineLoaded = await inferenceRef.current.loadModel();
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm",
        );

        handLandmarkerRef.current = await HandLandmarker.createFromOptions(
          vision,
          {
            baseOptions: {
              modelAssetPath: "/model/hand_landmarker.task",
              delegate: "GPU",
            },
            runningMode: "VIDEO",
            numHands: 2,
            minHandDetectionConfidence: 0.4,
            minHandPresenceConfidence: 0.4,
            minTrackingConfidence: 0.4,
          },
        );

        if (engineLoaded) {
          setModelLoaded(true);
          if (activeTab === "sign-to-text") startCamera();
        }
      } catch (error) {
        console.error("Initialization error:", error);
      }
    };

    // Setup Web Speech API Engine natively
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRecognition) {
      const recognition = new SpeechRecognition();
      recognition.continuous = false;
      recognition.interimResults = false;
      recognition.lang = "en-IN";

      recognition.onstart = () => {
        setIsListening(true);
      };

      recognition.onresult = (event) => {
        const transcript = event.results[0][0].transcript;
        const processedText = transcript.replace(/[^a-zA-Z0-9 ]/g, "");
        setInputText(processedText);
      };

      recognition.onerror = (event) => {
        console.error("Speech Recognition Error: ", event.error);
        setIsListening(false);
      };

      recognition.onend = () => {
        setIsListening(false);
      };

      recognitionRef.current = recognition;
    }

    initPipeline();
    return () => stopCamera();
  }, []);

  // Handle Tab Switching
  useEffect(() => {
    if (activeTab === "sign-to-text" && modelLoaded) {
      startCamera();
    } else {
      stopCamera();
    }
  }, [activeTab, facingMode, modelLoaded]);

  const toggleSpeechDictation = () => {
    if (!recognitionRef.current) {
      alert(
        "Speech Recognition is not supported by this browser environment. Ensure you are using Chrome, Safari, or Edge over secure HTTPS connections.",
      );
      return;
    }
    if (isListening) {
      recognitionRef.current.stop();
    } else {
      try {
        recognitionRef.current.start();
      } catch (e) {
        console.error("Recognition starting collision detected: ", e);
      }
    }
  };

  const startCamera = async () => {
    stopCamera();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode },
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.addEventListener("loadeddata", predictWebcam);
      }
      setStatus("READY");
    } catch (err) {
      setStatus("CAMERA ERROR");
    }
  };

  const stopCamera = () => {
    if (requestRef.current) cancelAnimationFrame(requestRef.current);
    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject.getTracks().forEach((t) => t.stop());
    }
  };

  const toggleCamera = () =>
    setFacingMode((prev) => (prev === "user" ? "environment" : "user"));

  const predictWebcam = async () => {
    if (
      !videoRef.current ||
      !canvasRef.current ||
      !handLandmarkerRef.current ||
      activeTab !== "sign-to-text"
    )
      return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");

    if (video.videoWidth === 0) {
      requestRef.current = requestAnimationFrame(predictWebcam);
      return;
    }

    if (canvas.width !== video.videoWidth) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    if (video.currentTime !== lastVideoTimeRef.current) {
      lastVideoTimeRef.current = video.currentTime;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const hiddenCanvas = document.createElement("canvas");
      hiddenCanvas.width = canvas.width;
      hiddenCanvas.height = canvas.height;
      const hCtx = hiddenCanvas.getContext("2d");

      if (facingMode === "user") {
        hCtx.translate(canvas.width, 0);
        hCtx.scale(-1, 1);
      }
      hCtx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const results = handLandmarkerRef.current.detectForVideo(
        hiddenCanvas,
        performance.now(),
      );

      if (results.landmarks && results.landmarks.length > 0) {
        setStatus(
          results.landmarks.length === 2 ? "BOTH HANDS" : "HAND DETECTED",
        );
        if (settingsRef.current.drawLandmarks) {
          results.landmarks.forEach((lm) => {
            drawConnectors(ctx, lm);
            drawLandmarks(ctx, lm);
          });
        }
      } else {
        setStatus("NO HAND");
      }

      const features = extractorRef.current.buildFeatureVector(
        results.landmarks,
        results.handednesses,
      );
      const { confThreshold, historySize, maxMissingFrames } =
        settingsRef.current;

      const predictionResult = await inferenceRef.current.predict(
        features,
        confThreshold,
        historySize,
        maxMissingFrames,
      );

      if (!predictionResult.isMissing) {
        setPrediction({
          label: predictionResult.label,
          confidence: predictionResult.confidence,
        });
        if (
          predictionResult.label !== "No Hand" &&
          predictionResult.label !== "Unknown"
        ) {
          setGeneratedText((prev) =>
            prev.length === 0 ||
            prev[prev.length - 1] !== predictionResult.label
              ? prev + predictionResult.label
              : prev,
          );
        }
      } else {
        setPrediction({ label: "-", confidence: 0 });
      }
    }
    requestRef.current = requestAnimationFrame(predictWebcam);
  };

  const drawConnectors = (ctx, landmarks) => {
    const connections = [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 4],
      [0, 5],
      [5, 6],
      [6, 7],
      [7, 8],
      [5, 9],
      [9, 10],
      [10, 11],
      [11, 12],
      [9, 13],
      [13, 14],
      [14, 15],
      [15, 16],
      [13, 17],
      [0, 17],
      [17, 18],
      [18, 19],
      [19, 20],
    ];
    ctx.strokeStyle = "#10B981";
    ctx.lineWidth = 3;
    const isFlipped = facingMode === "user";
    const getX = (x) =>
      isFlipped
        ? (1 - x) * canvasRef.current.width
        : x * canvasRef.current.width;
    const getY = (y) => y * canvasRef.current.height;

    for (const [start, end] of connections) {
      ctx.beginPath();
      ctx.moveTo(getX(landmarks[start].x), getY(landmarks[start].y));
      ctx.lineTo(getX(landmarks[end].x), getY(landmarks[end].y));
      ctx.stroke();
    }
  };

  const drawLandmarks = (ctx, landmarks) => {
    ctx.fillStyle = "#FF0000";
    const isFlipped = facingMode === "user";
    for (const point of landmarks) {
      const x = isFlipped
        ? (1 - point.x) * canvasRef.current.width
        : point.x * canvasRef.current.width;
      const y = point.y * canvasRef.current.height;
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, 2 * Math.PI);
      ctx.fill();
    }
  };

  // Controlled Sprite Animation Sequence Hook
  useEffect(() => {
    if (activeTab !== "text-to-sign" || !inputText) return;

    const chars = inputText
      .toUpperCase()
      .replace(/[^A-Z0-9]/g, "")
      .split("");
    if (chars.length === 0) return;

    if (!isPlaying) {
      setSpriteChar(chars[0]);
      return;
    }

    let index = 0;
    setSpriteChar(chars[index]);

    const interval = setInterval(() => {
      index = (index + 1) % chars.length;
      setSpriteChar(chars[index]);
    }, 1000);

    return () => clearInterval(interval);
  }, [inputText, activeTab, isPlaying]);

  const getSpritePercentagePosition = (char) => {
    const idx = CHAR_MAP.indexOf(char);
    if (idx === -1) return { x: 0, y: 0 };
    const row = Math.floor(idx / 6);
    const col = idx % 6;
    return { x: col * 20, y: row * 20 };
  };

  return (
    <div className={isDarkMode ? "dark" : ""}>
      <div className="min-h-screen bg-gray-100 dark:bg-[#171717] text-gray-900 dark:text-[#e3e3e3] transition-colors duration-300 pb-12 md:pb-0 flex flex-col">
        {/* Compact Navbar with Filter-Aware Image Logo Placement */}
        <header className="bg-white dark:bg-[#212121] shadow-sm border-b border-gray-200 dark:border-zinc-800 p-1.5 px-3 flex justify-between items-center sticky top-0 z-50 h-[50px] transition-colors duration-300">
          <div className="flex items-center gap-2 select-none">
            <img
              src="/image.png"
              alt="SanketAI Logo"
              className="h-6 w-auto object-contain dark:invert-0 invert transition-[filter] duration-300"
            />
            <span className="text-sm font-bold tracking-wide text-zinc-800 dark:text-zinc-200 hidden sm:inline">
              SanketAI
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            {/* Desktop Navigation Toggle matrix */}
            <div className="hidden md:flex items-center bg-gray-100 dark:bg-[#171717] p-0.5 rounded-full border border-gray-200 dark:border-zinc-800">
              <button
                onClick={() => setActiveTab("sign-to-text")}
                className={`flex items-center gap-1 px-3 py-1 rounded-full text-xs font-semibold transition ${activeTab === "sign-to-text" ? "bg-white dark:bg-[#212121] text-zinc-900 dark:text-white shadow-sm" : "text-gray-500 hover:text-gray-700 dark:hover:text-gray-300"}`}
              >
                <Video size={13} /> Live Camera
              </button>
              <button
                onClick={() => setActiveTab("text-to-sign")}
                className={`flex items-center gap-1 px-3 py-1 rounded-full text-xs font-semibold transition ${activeTab === "text-to-sign" ? "bg-white dark:bg-[#212121] text-zinc-900 dark:text-white shadow-sm" : "text-gray-500 hover:text-gray-700 dark:hover:text-gray-300"}`}
              >
                <Type size={13} /> Dictionary
              </button>
            </div>

            <div className="w-px h-5 bg-gray-200 dark:bg-zinc-800 hidden md:block" />

            <button
              onClick={() => setIsDarkMode(!isDarkMode)}
              className="p-1.5 bg-gray-100 dark:bg-[#171717] hover:bg-gray-200 dark:hover:bg-zinc-800 border border-transparent dark:border-zinc-800 rounded-full text-gray-600 dark:text-gray-300 transition"
            >
              {isDarkMode ? <Sun size={15} /> : <Moon size={15} />}
            </button>
            <button
              onClick={() => setShowSettings(!showSettings)}
              className={`p-1.5 rounded-full border transition ${showSettings ? "bg-gray-200 border-gray-300 dark:bg-zinc-800 dark:border-zinc-700 text-zinc-900 dark:text-white" : "bg-gray-100 dark:bg-[#171717] dark:border-zinc-800 text-gray-600 dark:text-gray-300 hover:bg-gray-200 dark:hover:bg-zinc-800"}`}
            >
              <Settings size={15} />
            </button>
          </div>
        </header>

        {/* Central Grid Workspace Wrapper */}
        <div className="flex-1 flex flex-col justify-center w-full min-h-[calc(100vh-50px)]">
          <main className="p-2 w-full max-w-7xl mx-auto flex flex-col md:flex-row gap-3 items-center md:items-stretch">
            {/* LEFT AREA: Visual Media Window Viewports */}
            <div className="w-full md:flex-1 flex flex-col gap-2 justify-center">
              {/* Realtime Video Stream Window */}
              {activeTab === "sign-to-text" && (
                <div className="relative w-full aspect-[3/4] md:aspect-auto md:h-[680px] md:max-w-5xl bg-gray-900 dark:bg-black rounded-2xl overflow-hidden shadow-sm border border-gray-200 dark:border-zinc-800 transition-colors">
                  {!modelLoaded && (
                    <div className="absolute inset-0 flex items-center justify-center text-white z-20 bg-black/80 font-mono text-xs">
                      LOADING MODEL NODES...
                    </div>
                  )}
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    className={`absolute inset-0 w-full h-full object-cover ${facingMode === "user" ? "scale-x-[-1]" : ""}`}
                  />
                  <canvas
                    ref={canvasRef}
                    className={`absolute inset-0 w-full h-full object-cover z-10 ${facingMode === "user" ? "scale-x-[-1]" : ""}`}
                  />

                  <div className="absolute top-2 right-2 z-20">
                    <button
                      onClick={toggleCamera}
                      className="bg-black/40 hover:bg-black/60 backdrop-blur p-2 rounded-full text-white transition"
                    >
                      <FlipHorizontal size={16} />
                    </button>
                  </div>
                  <div className="absolute top-2 left-2 z-20 bg-black/60 backdrop-blur px-2.5 py-0.5 rounded-md text-white text-[10px] font-mono tracking-widest uppercase">
                    {status}
                  </div>
                </div>
              )}

              {/* Text-to-Sign Balanced Container Image viewport */}
              {activeTab === "text-to-sign" && (
                <div className="w-full aspect-[3/4] md:aspect-auto md:h-[680px] md:max-w-5xl bg-gray-200 dark:bg-zinc-950 rounded-2xl overflow-hidden shadow-sm border border-gray-200 dark:border-zinc-800 flex flex-col items-center justify-center py-4 transition-colors">
                  {inputText ? (
                    <div className="w-full h-full flex flex-col items-center justify-center max-h-[600px] p-4">
                      <div className="w-full h-full max-w-[500px] max-h-[500px] aspect-square shadow-2xl rounded-xl overflow-hidden border border-gray-300 dark:border-zinc-800 bg-white dark:bg-black relative flex items-center justify-center transition-colors">
                        <div
                          className="w-full h-full bg-no-repeat dark:invert transition-[filter] duration-300"
                          style={{
                            backgroundImage: "url(/sprite_sheet.png)",
                            backgroundSize: "600% 600%",
                            backgroundPosition: `${getSpritePercentagePosition(spriteChar).x}% ${getSpritePercentagePosition(spriteChar).y}%`,
                            imageRendering: "auto",
                          }}
                        />
                      </div>
                      <div className="mt-4 text-zinc-800 dark:text-zinc-200 font-mono text-3xl font-bold bg-white dark:bg-[#212121] border border-gray-200 dark:border-zinc-800 px-6 py-1.5 rounded-xl shadow-sm select-none transition-colors">
                        {spriteChar}
                      </div>
                    </div>
                  ) : (
                    <div className="text-gray-500 dark:text-zinc-500 text-center px-4 text-xs select-none">
                      Enter letters or use dictation to play sign sequences.
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* RIGHT SIDEBAR: Equal-Height Control Sidebar Boxes (md:w-[440px] md:h-[680px]) */}
            <div className="w-full md:w-[440px] md:h-[680px] flex flex-col gap-3">
              {/* Dynamic Settings Parameter Container Grid */}
              {showSettings && (
                <div className="bg-white dark:bg-[#212121] rounded-2xl p-3 border border-gray-200 dark:border-zinc-800 shadow-sm animate-in fade-in slide-in-from-top-2 shrink-0">
                  <h3 className="font-bold text-gray-400 dark:text-zinc-500 mb-3 tracking-wide uppercase text-[10px]">
                    Pipeline Settings Matrix
                  </h3>
                  <div className="space-y-3.5 text-xs font-medium text-gray-600 dark:text-zinc-400">
                    <div>
                      <label className="flex justify-between mb-0.5">
                        <span>Confidence Cutoff</span>{" "}
                        <span className="text-zinc-800 dark:text-white font-mono">
                          {confThreshold}
                        </span>
                      </label>
                      <input
                        type="range"
                        min="0.3"
                        max="0.99"
                        step="0.05"
                        value={confThreshold}
                        onChange={(e) =>
                          setConfThreshold(parseFloat(e.target.value))
                        }
                        className="w-full h-1 bg-gray-200 dark:bg-zinc-800 rounded-lg appearance-none cursor-pointer accent-zinc-600 dark:accent-zinc-400"
                      />
                    </div>
                    <div>
                      <label className="flex justify-between mb-0.5">
                        <span>History Window Buffer</span>{" "}
                        <span className="text-zinc-800 dark:text-white font-mono">
                          {historySize}
                        </span>
                      </label>
                      <input
                        type="range"
                        min="5"
                        max="100"
                        step="5"
                        value={historySize}
                        onChange={(e) =>
                          setHistorySize(parseInt(e.target.value))
                        }
                        className="w-full h-1 bg-gray-200 dark:bg-zinc-800 rounded-lg appearance-none cursor-pointer accent-zinc-600 dark:accent-zinc-400"
                      />
                    </div>
                    <div>
                      <label className="flex justify-between mb-0.5">
                        <span>Missing Frames Tolerance</span>{" "}
                        <span className="text-zinc-800 dark:text-white font-mono">
                          {maxMissingFrames}
                        </span>
                      </label>
                      <input
                        type="range"
                        min="10"
                        max="90"
                        step="10"
                        value={maxMissingFrames}
                        onChange={(e) =>
                          setMaxMissingFrames(parseInt(e.target.value))
                        }
                        className="w-full h-1 bg-gray-200 dark:bg-zinc-800 rounded-lg appearance-none cursor-pointer accent-zinc-600 dark:accent-zinc-400"
                      />
                    </div>
                    <label className="flex items-center gap-2.5 pt-2.5 border-t border-gray-100 dark:border-zinc-800 cursor-pointer text-xs">
                      <input
                        type="checkbox"
                        checked={drawLandmarksState}
                        onChange={(e) =>
                          setDrawLandmarksState(e.target.checked)
                        }
                        className="w-4 h-4 rounded text-zinc-700 bg-gray-100 dark:bg-zinc-800 border-gray-300 dark:border-zinc-700 accent-zinc-600"
                      />
                      Overlay Skeleton Keypoints
                    </label>
                  </div>
                </div>
              )}

              {/* TAB 1: Sign-to-Text Transcription Panel */}
              {activeTab === "sign-to-text" && (
                <div className="bg-white dark:bg-[#212121] rounded-2xl p-3 border border-gray-200 dark:border-zinc-800 shadow-sm flex flex-col flex-1 min-h-0">
                  <div className="flex justify-between items-center mb-2 shrink-0">
                    <span className="text-gray-400 dark:text-zinc-500 text-[10px] font-bold uppercase tracking-wider">
                      Telemetry Detection
                    </span>
                    <span className="text-zinc-800 dark:text-zinc-100 font-black text-xl flex items-baseline gap-1">
                      {prediction.label}{" "}
                      <span className="text-xs font-normal text-gray-400 dark:text-zinc-500 font-mono">
                        ({(prediction.confidence * 100).toFixed(0)}%)
                      </span>
                    </span>
                  </div>

                  <textarea
                    readOnly
                    value={generatedText}
                    placeholder="Awaiting manual gestures..."
                    className="w-full flex-1 bg-gray-50 dark:bg-[#171717] rounded-xl p-2.5 resize-none outline-none text-gray-800 dark:text-gray-200 border border-gray-100 dark:border-zinc-800 text-base leading-relaxed shadow-inner font-sans min-h-0"
                  />

                  <div className="flex gap-2 mt-2.5 shrink-0">
                    <button
                      onClick={() =>
                        window.speechSynthesis.speak(
                          new SpeechSynthesisUtterance(generatedText),
                        )
                      }
                      className="flex-1 bg-zinc-800 hover:bg-zinc-700 dark:bg-[#171717] dark:hover:bg-zinc-800 text-white dark:text-zinc-200 border border-zinc-700 dark:border-zinc-800 py-2 rounded-xl text-xs font-semibold flex justify-center items-center gap-1.5 transition active:scale-95"
                    >
                      <Volume2 size={14} /> Speak Output
                    </button>
                    <button
                      onClick={() => {
                        setGeneratedText("");
                        inferenceRef.current.predictionHistory = [];
                      }}
                      className="bg-red-50 hover:bg-red-100 dark:bg-red-900/10 dark:hover:bg-red-900/20 text-red-600 dark:text-red-400 px-3 rounded-xl transition active:scale-95 border border-red-100 dark:border-red-900/20"
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                </div>
              )}

              {/* TAB 2: Text-to-Sign Large Textarea Translation Input Terminal Block */}
              {activeTab === "text-to-sign" && (
                <div className="bg-white dark:bg-[#212121] rounded-2xl p-3 border border-gray-200 dark:border-zinc-800 shadow-sm flex flex-col flex-1 min-h-0">
                  <div className="flex justify-between items-center mb-2 shrink-0">
                    <span className="text-gray-400 dark:text-zinc-500 text-[10px] font-bold uppercase tracking-wider">
                      Phrase Dictionary Lookup
                    </span>

                    {/* Dual Controllers: Mic & Play/Pause */}
                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => setIsPlaying(!isPlaying)}
                        disabled={!inputText}
                        className={`p-2 rounded-xl transition border active:scale-95 flex items-center justify-center ${
                          isPlaying
                            ? "bg-zinc-800 dark:bg-[#171717] text-white border-transparent shadow-sm"
                            : "bg-gray-50 dark:bg-[#171717] hover:bg-gray-100 dark:hover:bg-zinc-800 text-gray-600 dark:text-gray-300 border-gray-200 dark:border-zinc-800 shadow-sm disabled:opacity-50"
                        }`}
                        title={isPlaying ? "Pause Sequence" : "Play Sequence"}
                      >
                        {isPlaying ? (
                          <Pause size={14} />
                        ) : (
                          <Play size={14} className="ml-0.5" />
                        )}
                      </button>
                      <button
                        onClick={toggleSpeechDictation}
                        className={`p-2 rounded-xl transition border active:scale-95 flex items-center justify-center ${
                          isListening
                            ? "bg-red-500 hover:bg-red-600 text-white border-transparent animate-pulse"
                            : "bg-gray-50 dark:bg-[#171717] hover:bg-gray-100 dark:hover:bg-zinc-800 text-gray-600 dark:text-gray-300 border-gray-200 dark:border-zinc-800 shadow-sm"
                        }`}
                        title={
                          isListening
                            ? "Stop Voice Tracking"
                            : "Start Voice Dictation"
                        }
                      >
                        {isListening ? <MicOff size={14} /> : <Mic size={14} />}
                      </button>
                    </div>
                  </div>

                  <textarea
                    value={inputText}
                    onChange={(e) => setInputText(e.target.value)}
                    placeholder={
                      isListening
                        ? "Listening closely to incoming voice streams..."
                        : "Type text blocks here to translate into signs..."
                    }
                    className="w-full flex-1 bg-gray-50 dark:bg-[#171717] rounded-xl p-2.5 resize-none outline-none text-gray-800 dark:text-gray-200 border border-gray-100 dark:border-zinc-800 text-base leading-relaxed shadow-inner font-sans min-h-0 uppercase font-mono transition-colors"
                  />

                  <p className="text-[10px] text-gray-400 dark:text-zinc-500 mt-2.5 leading-relaxed shrink-0 border-t border-gray-100 dark:border-zinc-800 pt-2.5 select-none">
                    {isListening
                      ? "Audio stream configuration active. Speak values clearly..."
                      : "Input logs directly or use dictation. Click Play above to render the animated ISL gesture frames sequentially."}
                  </p>
                </div>
              )}
            </div>
          </main>
        </div>

        {/* Mobile View Bottom Navigation Bar (Hidden on Desktop) */}
        <nav className="md:hidden fixed bottom-0 left-0 w-full bg-white dark:bg-[#212121] border-t border-gray-200 dark:border-zinc-800 flex justify-around p-0.5 pb-2 z-50 transition-colors">
          <button
            onClick={() => setActiveTab("sign-to-text")}
            className={`flex flex-col items-center gap-0 w-1/2 py-0.5 rounded-lg transition ${activeTab === "sign-to-text" ? "text-zinc-900 dark:text-white bg-gray-100 dark:bg-zinc-800" : "text-gray-400 dark:text-zinc-500"}`}
          >
            <Video size={16} />
            <span className="text-[8px] font-bold uppercase tracking-wider">
              Live Feed
            </span>
          </button>
          <button
            onClick={() => setActiveTab("text-to-sign")}
            className={`flex flex-col items-center gap-0 w-1/2 py-0.5 rounded-lg transition ${activeTab === "text-to-sign" ? "text-zinc-900 dark:text-white bg-gray-100 dark:bg-zinc-800" : "text-gray-400 dark:text-zinc-500"}`}
          >
            <Type size={16} />
            <span className="text-[8px] font-bold uppercase tracking-wider">
              Dictionary
            </span>
          </button>
        </nav>
      </div>
    </div>
  );
}
