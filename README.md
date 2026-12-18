![Dual-hand gesture recognition](assets/banner.svg)

# Dual-hand gesture recognition

![ESP32](https://img.shields.io/badge/ESP32-BLE-125B67?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-265CA0?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-B44D08?style=flat-square)
![Dataset](https://img.shields.io/badge/recordings-156-335449?style=flat-square)

I wanted to recognize signs where the pose of one hand tells only part of the story. Our team built two sensor gloves and paired their readings on a computer. Hold a recorded pose and the computer displays its label or speaks a phrase. The artificial neural network (ANN) uses finger bends and acceleration from both hands in the same prediction.

[Try the data](#try-the-data) · [Build the gloves](#build-the-gloves) · [Compare models](#compare-models) · [Explore the vocabulary](#vocabulary)

![Both prototype gloves with finger sensors, controllers and batteries](assets/gloves.jpg)

**Scope** · This student prototype recognizes 15 predefined poses, including rest and custom gestures. The phrases are demonstration mappings. Continuous sign-language translation and performance across unfamiliar wearers remain open research questions.

## From a bend to a word

```mermaid
flowchart LR
  L[Left ESP32] -->|BLE| P[Pair frames within 80 ms]
  R[Right ESP32-S3] -->|BLE| P
  P --> F[27 features]
  F --> A[ANN on computer]
  A --> S[10 stable predictions]
  S --> T[Text]
  S --> V[Optional offline speech]
```

Each hand contributes five flex readings and three accelerometer axes. [Feature extraction](gestures.py) adds eight right-minus-left differences, two flex sums and the absolute difference between those sums. Training and inference share the same function.

[Live recognition](live.py) accepts a label after ten consecutive predictions at or above 80% confidence. Holding the pose keeps speech from repeating. The `rest` label stays silent.

## Try the data

Use Python 3.12 from the repository root. The first example runs without gloves or TensorFlow.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scikit-learn
python -m unittest discover -s tests -v
python train.py --model rf
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. To train the neural network and enable BLE and speech, run the following commands.

```bash
python -m pip install -r requirements.txt
python train.py --model both
```

Run `python -m unittest discover -s tests -v` again after training on the bundled data. The optional saved-model test reloads the ANN through the live receiver and reports its holdout scores.

The trainer writes a local Keras model and a JSON file containing the training means, scales and label order under `models/`. Keep these files together. No downloaded pickle files are needed.

## Compare models

| Model | Configuration | Held-out frame accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| Random forest | 200 trees, depth 20, seed 42 | 94.82% | 0.9303 |
| Dense ANN | 256 → 128 → 64 → 32 → 15, dropout, Adam | 92.86% | 0.9067 |

[Compare all 15 labels and the evaluation environment](RESULTS.md). The forest scored higher overall, but the ANN recognized **point** more reliably (F1 of 0.8101 versus 0.6319). The ANN struggled most with the custom **Domain Expansion Infinite Void** pose, detecting only 34.27% of its test frames. I would collect more independent takes of that pose before expanding the vocabulary.

<details>
<summary>How the split works and what the scores mean</summary>

[The dataset](data/recordings.csv) contains 96,500 paired frames from 156 recording files. Recording IDs replace filenames and timestamps. The final fifth of sorted recording IDs per class, rounded down with a minimum of one, forms the test set. Every recording stays intact. The split yields 70,500 training frames and 26,000 test frames.

Some labels have only two recordings. Adjacent frames are correlated, and the data lacks wearer IDs. These figures measure performance on held-out recordings and cannot establish generalization to new people. Live smoothing and speech are outside this evaluation.

The curated [training script](train.py) uses the original ANN layer widths with 20 fixed epochs by default and fits normalization exclusively on training data. The historical training log covered only nine classes, so its accuracy is excluded.

</details>

## Build the gloves

| Component | Left glove | Right glove |
| --- | --- | --- |
| Controller and sketch | [ESP32](firmware/left/left.ino) | [ESP32-S3](firmware/right/right.ino) |
| Flex sensors F1–F5 · GPIO | 13, 12, 14, 33, 32 | 4, 5, 6, 7, 3 |
| MPU6050 · SDA / SCL | 21 / 22 | 21 / 12 |
| BLE name | LEFT_HAND | RIGHT_HAND |

Each glove has five flex sensors and one MPU6050. With both gloves flat and still, compare the three accelerometer readings to the intended neutral position and adjust the offsets in each sketch. Record open and closed hand readings before collecting training poses. Changing sensor placement can shift these ranges, so collect new examples when the fit changes.

1. In Arduino IDE, install the Espressif ESP32 board package, select the matching board for each glove and upload its sketch. Check the prototype pin assignments and accelerometer offsets against your boards.
2. Open each serial monitor at 115200 baud. Verify that the five readings change as the fingers bend and AX, AY and AZ respond to tilt. Each board targets 20 notifications per second.
3. Enable Bluetooth on a computer supporting two simultaneous BLE connections. After training, run `python live.py` for text or `python live.py --speak` for local speech. Linux speech may require eSpeak NG. Stop with Ctrl+C.

<details>
<summary>Collect your own calibration data and troubleshoot pairing</summary>

Run `python live.py --record fist --samples 500` while holding the pose. Each run appends a new recording to `local.csv`. Repeat with separate takes for at least two labels and at least two recordings each. Train with `python train.py --data local.csv`. This replaces the current local ANN and feature metadata.

The receiver scans for the two advertised names. Use one pair of gloves at a time. If pairing times out, verify that each board advertises, that other clients have disconnected and that both boards run the sketches in this repository. Each 17-byte BLE notification contains a hand byte (R or L), then F1–F5 and AX, AY, AZ as little-endian signed 16-bit integers. Serial output remains human-readable. Older text-only BLE firmware is incompatible. The parser discards incomplete frames. During speech, the receiver keeps the newest pair to avoid a backlog.

</details>

## Vocabulary

| Group | Recorded labels |
| --- | --- |
| Hand shapes | fist, open_hand, point, ok, thumbs_up, peace |
| Objects and expressions | house, book, Hug, what is the time, my name is, namaste |
| Custom poses | Domain Expansion Infinite Void, Multi-Shadow Clone Jutsu |
| Neutral | rest |

## Next experiments

- Test an LSTM on gesture sequences to explore transitions between poses.
- Evaluate on-device inference on ESP32 hardware.
- Explore a single glove controlling a six-degree-of-freedom robotic arm as a sixth-semester follow-up.

## Team

Design Thinking and Innovation · Batch 12 · Abishek C, Tarunkumar M, Teja S and Varun A.

This edition consolidates the team's collection, training and prediction scripts, adapts both glove sketches to binary BLE frames and uses offline speech. Both sketches compiled with Arduino-ESP32 3.2.1 for ESP32 Dev Module (left) and ESP32S3 Dev Module (right). Five Python tests passed, including a reload of the saved ANN. Live pairing, physical gesture recognition and audible playback still need bench testing with this edition.
