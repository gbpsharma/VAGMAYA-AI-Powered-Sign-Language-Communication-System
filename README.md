# VAGMAYA - AI Powered Sign Language Communication System

## Overview

VAGMAYA is an AI-powered web application designed to bridge communication barriers for individuals who use sign language. The system recognizes American Sign Language (ASL) hand gestures in real time using computer vision and deep learning techniques, converts them into text and provides speech output through Text-to-Speech (TTS).

The project aims to improve accessibility and communication for people with hearing and speech impairments while also assisting visually impaired users through audio feedback.

---

## Features

* Real-time ASL hand gesture recognition
* MediaPipe-based hand landmark detection
* Deep learning classification using EfficientNetB0
* Live webcam integration
* Real-time prediction confidence display
* Sentence builder interface
* Add Letter functionality
* Space, Backspace and Clear controls
* Text-to-Speech (TTS) output
* Browser-based interactive interface
* Professional responsive dashboard UI

---

## Technology Stack

### Frontend

* HTML5
* CSS3
* JavaScript
* MediaPipe Hands

### Backend

* Flask
* Python

### Deep Learning

* TensorFlow
* Keras
* EfficientNetB0

### Computer Vision

* OpenCV
* MediaPipe

---

## Project Architecture

```text
Webcam Input
      │
      ▼
MediaPipe Hand Detection
      │
      ▼
Hand Region Extraction
      │
      ▼
EfficientNetB0 Model
      │
      ▼
ASL Character Prediction
      │
      ▼
Sentence Builder
      │
      ▼
Text-to-Speech Output
```

---

## Dataset

The model was trained using a combined American Sign Language dataset containing:

* ASL Alphabets (A-Z)
* ASL Digits (0-9)
* Multiple hand gesture variations
* Thousands of labeled hand sign images

Dataset Source:

https://www.kaggle.com/datasets/vignonantoine/combinedasldatasets

---

## Model Information

### Architecture

* EfficientNetB0
* Transfer Learning
* Image Size: 224 × 224
* Optimizer: Adam
* Loss Function: Categorical Crossentropy with Label Smoothing

### Data Augmentation

* Rotation
* Zoom
* Width Shift
* Height Shift
* Brightness Adjustment
* Shear Transformations

---

## Folder Structure

```text
VAGMAYA/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── services/
│   └── predictor.py
│
├── static/
│   ├── css/
│   │   └── style.css
│   │
│   └── js/
│       └── script.js
│
├── templates/
│   └── index.html
│
├── training/
│   └── train_efficientnet.py
│
├── dataset/
│
└── models/
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/VAGMAYA.git
cd VAGMAYA
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

---

## Usage

1. Open the application.
2. Allow webcam access.
3. Show ASL hand signs in front of the camera.
4. Observe live predictions and confidence scores.
5. Add recognized letters to the sentence builder.
6. Use Space and Backspace controls for sentence formation.
7. Click Speak to convert the generated sentence into speech.

---

## Future Enhancements

* Word-level sign recognition
* Sentence-level sign translation
* Transformer-based sequence modeling
* Multi-language support
* Cloud deployment
* Mobile application
* Voice-to-Sign translation
* Enhanced accessibility features

---

## Applications

* Assistive communication systems
* Educational platforms
* Accessibility solutions
* Human-computer interaction
* Sign language learning tools
* Inclusive technology development

---

This project is developed for educational and research purposes.
