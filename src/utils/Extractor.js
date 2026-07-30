// const LANDMARKS_PER_HAND = 21;
// const FEATURES_PER_LANDMARK = 3;
// const HAND_FEATURE_SIZE = LANDMARKS_PER_HAND * FEATURES_PER_LANDMARK; // 63
// const TOTAL_FEATURE_SIZE = HAND_FEATURE_SIZE * 2; // 126

// // Map of two-hand signs matching your Python configuration
// const TWO_HAND_SIGNS = new Set([
//   "A",
//   "B",
//   "D",
//   "E",
//   "F",
//   "G",
//   "H",
//   "J",
//   "K",
//   "M",
//   "N",
//   "P",
//   "Q",
//   "R",
//   "S",
//   "T",
//   "W",
//   "X",
//   "Y",
//   "Z",
// ]);

// export class LandmarkExtractor {
//   normalizeHand(landmarks) {
//     const wrist = landmarks[0];
//     const wx = wrist.x;
//     const wy = wrist.y;
//     const wz = wrist.z;

//     let maxDistance = 0.0;

//     // Scale Normalization: Use maximum wrist distance
//     for (const lm of landmarks) {
//       const distance = Math.sqrt(
//         Math.pow(lm.x - wx, 2) +
//           Math.pow(lm.y - wy, 2) +
//           Math.pow(lm.z - wz, 2),
//       );
//       if (distance > maxDistance) {
//         maxDistance = distance;
//       }
//     }

//     const scale = Math.max(maxDistance, 1e-6);
//     const normalized = [];

//     // Translation + Scale Invariance
//     for (const lm of landmarks) {
//       normalized.push((lm.x - wx) / scale);
//       normalized.push((lm.y - wy) / scale);
//       normalized.push((lm.z - wz) / scale);
//     }

//     return normalized;
//   }

//   mirrorHandFeatures(features) {
//     const mirrored = [...features];
//     for (let i = 0; i < mirrored.length; i += 3) {
//       mirrored[i] = -mirrored[i]; // Mirror X only
//     }
//     return mirrored;
//   }

//   buildFeatureVector(landmarksArray, handednesses, signLabel = null) {
//     if (!landmarksArray || landmarksArray.length === 0) return null;

//     let leftHandFeatures = new Array(HAND_FEATURE_SIZE).fill(0.0);
//     let rightHandFeatures = new Array(HAND_FEATURE_SIZE).fill(0.0);
//     const detectedHands = [];

//     for (let i = 0; i < landmarksArray.length; i++) {
//       // 🐛 FIX: Invert the new Tasks Vision handedness back to Legacy Python behavior
//       const rawLabel = handednesses[i][0].categoryName;
//       const handLabel = rawLabel === "Left" ? "Right" : "Left";

//       const normalized = this.normalizeHand(landmarksArray[i]);

//       detectedHands.push({
//         label: handLabel,
//         features: normalized,
//       });
//     }

//     // Strict two-hand validation
//     if (signLabel !== null && TWO_HAND_SIGNS.has(signLabel)) {
//       if (detectedHands.length !== 2) return null;
//     }

//     // Single Hand Normalization (Always map to LEFT SLOT)
//     if (detectedHands.length === 1) {
//       const hand = detectedHands[0];
//       let features = hand.features;

//       if (hand.label === "Right") {
//         features = this.mirrorHandFeatures(features);
//       }
//       leftHandFeatures = features;
//     }
//     // Two Hands Normalization
//     else {
//       for (const hand of detectedHands) {
//         if (hand.label === "Left") {
//           leftHandFeatures = hand.features;
//         } else if (hand.label === "Right") {
//           rightHandFeatures = hand.features;
//         }
//       }
//     }

//     return [...leftHandFeatures, ...rightHandFeatures];
//   }
// }

// -------------------------------------------------------------------------------------------------
//                      NEW UPDATED UI CODE
// -------------------------------------------------------------------------------------------------

const LANDMARKS_PER_HAND = 21;
const FEATURES_PER_LANDMARK = 3;
const HAND_FEATURE_SIZE = LANDMARKS_PER_HAND * FEATURES_PER_LANDMARK; // 63

const TWO_HAND_SIGNS = new Set([
  "A",
  "B",
  "D",
  "E",
  "F",
  "G",
  "H",
  "J",
  "K",
  "M",
  "N",
  "P",
  "Q",
  "R",
  "S",
  "T",
  "W",
  "X",
  "Y",
  "Z",
]);

export class LandmarkExtractor {
  normalizeHand(landmarks) {
    const wrist = landmarks[0];
    const wx = wrist.x;
    const wy = wrist.y;
    const wz = wrist.z;

    let maxDistance = 0.0;

    for (const lm of landmarks) {
      const distance = Math.sqrt(
        Math.pow(lm.x - wx, 2) +
          Math.pow(lm.y - wy, 2) +
          Math.pow(lm.z - wz, 2),
      );
      if (distance > maxDistance) maxDistance = distance;
    }

    const scale = Math.max(maxDistance, 1e-6);
    const normalized = [];

    for (const lm of landmarks) {
      normalized.push((lm.x - wx) / scale);
      normalized.push((lm.y - wy) / scale);
      normalized.push((lm.z - wz) / scale);
    }
    return normalized;
  }

  mirrorHandFeatures(features) {
    const mirrored = [...features];
    for (let i = 0; i < mirrored.length; i += 3) {
      mirrored[i] = -mirrored[i];
    }
    return mirrored;
  }

  buildFeatureVector(landmarksArray, handednesses, signLabel = null) {
    if (!landmarksArray || landmarksArray.length === 0) return null;

    let leftHandFeatures = new Array(HAND_FEATURE_SIZE).fill(0.0);
    let rightHandFeatures = new Array(HAND_FEATURE_SIZE).fill(0.0);
    const detectedHands = [];

    for (let i = 0; i < landmarksArray.length; i++) {
      if (!handednesses[i] || handednesses[i].length === 0) continue;

      const rawLabel = handednesses[i][0].categoryName;
      const handLabel = rawLabel === "Left" ? "Right" : "Left";
      const normalized = this.normalizeHand(landmarksArray[i]);

      detectedHands.push({ label: handLabel, features: normalized });
    }

    if (signLabel !== null && TWO_HAND_SIGNS.has(signLabel)) {
      if (detectedHands.length !== 2) return null;
    }

    if (detectedHands.length === 1) {
      const hand = detectedHands[0];
      let features = hand.features;
      if (hand.label === "Right") {
        features = this.mirrorHandFeatures(features);
      }
      leftHandFeatures = features;
    } else {
      for (const hand of detectedHands) {
        if (hand.label === "Left") leftHandFeatures = hand.features;
        else if (hand.label === "Right") rightHandFeatures = hand.features;
      }
    }
    return [...leftHandFeatures, ...rightHandFeatures];
  }
}
