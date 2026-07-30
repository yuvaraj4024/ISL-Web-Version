// import * as ort from "onnxruntime-web";

// const SMOOTH_ALPHA = 0.3;
// const CONF_THRESHOLD = 0.8;
// const PREDICTION_HISTORY_SIZE = 60;
// const MAX_MISSING_FRAMES = 30;

// export class InferenceEngine {
//   constructor() {
//     this.session = null;
//     this.labels = [];
//     this.previousFeatures = null;
//     this.predictionHistory = [];
//     this.missingFrames = 0;
//     this.lastValidLabel = null;
//     this.lastValidConfidence = 0.0;
//   }

//   async loadModel() {
//     try {
//       // Load the model
//       this.session = await ort.InferenceSession.create(
//         "/model/best_model.onnx",
//         {
//           executionProviders: ["wasm"],
//         },
//       );
//       // Load the labels
//       const response = await fetch("/model/labels.json");
//       this.labels = await response.json();
//       return true;
//     } catch (error) {
//       console.error("Failed to load ONNX model or labels:", error);
//       return false;
//     }
//   }

//   softmax(arr) {
//     const max = Math.max(...arr);
//     const exps = arr.map((x) => Math.exp(x - max));
//     const sumExps = exps.reduce((a, b) => a + b, 0);
//     return exps.map((x) => x / sumExps);
//   }

//   getMostCommon(arr) {
//     const counts = arr.reduce((acc, val) => {
//       acc[val] = (acc[val] || 0) + 1;
//       return acc;
//     }, {});
//     return Object.keys(counts).reduce((a, b) =>
//       counts[a] > counts[b] ? a : b,
//     );
//   }

//   async predict(features) {
//     if (!this.session || !features) {
//       this.missingFrames++;

//       if (this.lastValidLabel && this.missingFrames < MAX_MISSING_FRAMES) {
//         return {
//           label: this.lastValidLabel,
//           confidence: this.lastValidConfidence,
//           top10: [],
//           isMissing: true,
//         };
//       }
//       this.previousFeatures = null;
//       return { label: "No Hand", confidence: 0, top10: [], isMissing: true };
//     }

//     this.missingFrames = 0;

//     // Exponential Smoothing
//     let smoothed;
//     if (!this.previousFeatures) {
//       smoothed = features;
//     } else {
//       smoothed = features.map(
//         (feat, i) =>
//           SMOOTH_ALPHA * feat + (1.0 - SMOOTH_ALPHA) * this.previousFeatures[i],
//       );
//     }
//     this.previousFeatures = smoothed;

//     // Prepare Tensor [1, 126]
//     const tensorData = new Float32Array(smoothed);
//     const tensor = new ort.Tensor("float32", tensorData, [1, 126]);

//     // Get input name dynamically
//     const inputName = this.session.inputNames[0];
//     const feeds = { [inputName]: tensor };

//     // Run Inference
//     const results = await this.session.run(feeds);
//     const outputName = this.session.outputNames[0];
//     const logits = results[outputName].data;

//     // Apply Softmax
//     const probs = this.softmax(Array.from(logits));

//     // Map probabilities to labels and sort
//     const probData = probs
//       .map((prob, index) => ({
//         label: this.labels[index],
//         prob: prob,
//       }))
//       .sort((a, b) => b.prob - a.prob);

//     const top10 = probData.slice(0, 10);
//     const bestMatch = top10[0];

//     let displayLabel = "Unknown";

//     // Confidence Threshold Logic
//     if (bestMatch.prob >= CONF_THRESHOLD) {
//       this.predictionHistory.push(bestMatch.label);
//       if (this.predictionHistory.length > PREDICTION_HISTORY_SIZE) {
//         this.predictionHistory.shift();
//       }

//       const stableLabel = this.getMostCommon(this.predictionHistory);
//       displayLabel = stableLabel;
//       this.lastValidLabel = stableLabel;
//       this.lastValidConfidence = bestMatch.prob;
//     } else if (this.lastValidLabel) {
//       displayLabel = this.lastValidLabel;
//     }

//     return {
//       label: displayLabel,
//       confidence: this.lastValidConfidence,
//       top10: top10,
//       isMissing: false,
//     };
//   }
// }

// -------------------------------------------------------------------------------------------------
//                      NEW UPDATED UI CODE
// -------------------------------------------------------------------------------------------------

// import * as ort from "onnxruntime-web";

// const SMOOTH_ALPHA = 0.3;

// export class InferenceEngine {
//   constructor() {
//     this.session = null;
//     this.labels = [];
//     this.previousFeatures = null;
//     this.predictionHistory = [];
//     this.missingFrames = 0;
//     this.lastValidLabel = null;
//     this.lastValidConfidence = 0.0;
//   }

//   async loadModel() {
//     try {
//       this.session = await ort.InferenceSession.create(
//         "/model/best_model.onnx",
//         { executionProviders: ["wasm"] },
//       );
//       const response = await fetch("/model/labels.json");
//       this.labels = await response.json();
//       return true;
//     } catch (error) {
//       console.error("Failed to load ONNX model or labels:", error);
//       return false;
//     }
//   }

//   softmax(arr) {
//     const max = Math.max(...arr);
//     const exps = arr.map((x) => Math.exp(x - max));
//     const sumExps = exps.reduce((a, b) => a + b, 0);
//     return exps.map((x) => x / sumExps);
//   }

//   getMostCommon(arr) {
//     const counts = arr.reduce((acc, val) => {
//       acc[val] = (acc[val] || 0) + 1;
//       return acc;
//     }, {});
//     return Object.keys(counts).reduce((a, b) =>
//       counts[a] > counts[b] ? a : b,
//     );
//   }

//   // Now accepts dynamic settings from the UI state
//   async predict(features, confThreshold, historySize, maxMissingFrames) {
//     if (!this.session || !features) {
//       this.missingFrames++;

//       if (this.lastValidLabel && this.missingFrames < maxMissingFrames) {
//         return {
//           label: this.lastValidLabel,
//           confidence: this.lastValidConfidence,
//           top10: [],
//           isMissing: true,
//         };
//       }
//       this.previousFeatures = null;
//       return { label: "No Hand", confidence: 0, top10: [], isMissing: true };
//     }

//     this.missingFrames = 0;

//     let smoothed;
//     if (!this.previousFeatures) {
//       smoothed = features;
//     } else {
//       smoothed = features.map(
//         (feat, i) =>
//           SMOOTH_ALPHA * feat + (1.0 - SMOOTH_ALPHA) * this.previousFeatures[i],
//       );
//     }
//     this.previousFeatures = smoothed;

//     const tensorData = new Float32Array(smoothed);
//     const tensor = new ort.Tensor("float32", tensorData, [1, 126]);

//     const inputName = this.session.inputNames[0];
//     const results = await this.session.run({ [inputName]: tensor });
//     const probs = this.softmax(
//       Array.from(results[this.session.outputNames[0]].data),
//     );

//     const probData = probs
//       .map((prob, index) => ({
//         label: this.labels[index],
//         prob: prob,
//       }))
//       .sort((a, b) => b.prob - a.prob);

//     const top10 = probData.slice(0, 10);
//     const bestMatch = top10[0];

//     let displayLabel = "Unknown";

//     if (bestMatch.prob >= confThreshold) {
//       this.predictionHistory.push(bestMatch.label);
//       if (this.predictionHistory.length > historySize) {
//         this.predictionHistory.shift(); // Keep window size dynamic
//       }

//       const stableLabel = this.getMostCommon(this.predictionHistory);
//       displayLabel = stableLabel;
//       this.lastValidLabel = stableLabel;
//       this.lastValidConfidence = bestMatch.prob;
//     } else if (this.lastValidLabel) {
//       displayLabel = this.lastValidLabel;
//     }

//     return {
//       label: displayLabel,
//       confidence: this.lastValidConfidence,
//       top10: top10,
//       isMissing: false,
//     };
//   }
// }

// -------------------------------------------------------------------------------------------------
//                      NEW UPDATED UI CODE
// -------------------------------------------------------------------------------------------------

import * as ort from "onnxruntime-web";

// 🚀 OPTIMIZATION 1: Enable ONNX WebAssembly SIMD & Multithreading
// This tells ONNX to use multiple CPU cores and SIMD instructions for lightning-fast math
ort.env.wasm.numThreads = Math.min(navigator.hardwareConcurrency || 4, 1);
ort.env.wasm.simd = true;

const SMOOTH_ALPHA = 0.3;

export class InferenceEngine {
  constructor() {
    this.session = null;
    this.labels = [];
    this.previousFeatures = null;
    this.predictionHistory = [];
    this.missingFrames = 0;
    this.lastValidLabel = null;
    this.lastValidConfidence = 0.0;
  }

  async loadModel() {
    try {
      this.session = await ort.InferenceSession.create(
        "/model/best_model.onnx",
        {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all", // Forces ONNX to fully optimize the neural network graph
        },
      );
      const response = await fetch("/model/labels.json");
      this.labels = await response.json();
      return true;
    } catch (error) {
      console.error("Failed to load ONNX model or labels:", error);
      return false;
    }
  }

  softmax(arr) {
    const max = Math.max(...arr);
    const exps = arr.map((x) => Math.exp(x - max));
    const sumExps = exps.reduce((a, b) => a + b, 0);
    return exps.map((x) => x / sumExps);
  }

  getMostCommon(arr) {
    const counts = arr.reduce((acc, val) => {
      acc[val] = (acc[val] || 0) + 1;
      return acc;
    }, {});
    return Object.keys(counts).reduce((a, b) =>
      counts[a] > counts[b] ? a : b,
    );
  }

  async predict(features, confThreshold, historySize, maxMissingFrames) {
    if (!this.session || !features) {
      this.missingFrames++;

      if (this.lastValidLabel && this.missingFrames < maxMissingFrames) {
        return {
          label: this.lastValidLabel,
          confidence: this.lastValidConfidence,
          top10: [],
          isMissing: true,
        };
      }
      this.previousFeatures = null;
      return { label: "No Hand", confidence: 0, top10: [], isMissing: true };
    }

    this.missingFrames = 0;

    let smoothed;
    if (!this.previousFeatures) {
      smoothed = features;
    } else {
      // Exponential moving average to smooth hand tremors
      smoothed = features.map(
        (feat, i) =>
          SMOOTH_ALPHA * feat + (1.0 - SMOOTH_ALPHA) * this.previousFeatures[i],
      );
    }
    this.previousFeatures = smoothed;

    const tensorData = new Float32Array(smoothed);
    const tensor = new ort.Tensor("float32", tensorData, [1, 126]);

    const inputName = this.session.inputNames[0];
    const results = await this.session.run({ [inputName]: tensor });
    const probs = this.softmax(
      Array.from(results[this.session.outputNames[0]].data),
    );

    const probData = probs
      .map((prob, index) => ({
        label: this.labels[index],
        prob: prob,
      }))
      .sort((a, b) => b.prob - a.prob);

    const top10 = probData.slice(0, 10);
    const bestMatch = top10[0];

    let displayLabel = "Unknown";

    if (bestMatch.prob >= confThreshold) {
      this.predictionHistory.push(bestMatch.label);
      if (this.predictionHistory.length > historySize) {
        this.predictionHistory.shift();
      }

      const stableLabel = this.getMostCommon(this.predictionHistory);
      displayLabel = stableLabel;
      this.lastValidLabel = stableLabel;
      this.lastValidConfidence = bestMatch.prob;
    } else if (this.lastValidLabel) {
      displayLabel = this.lastValidLabel;
    }

    return {
      label: displayLabel,
      confidence: this.lastValidConfidence,
      top10: top10,
      isMissing: false,
    };
  }
}
