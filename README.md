# Driver Monitoring System (DMS)

## Overview

This project focuses on developing a real-time Driver Monitoring System (DMS) using computer vision and deep learning techniques.

The system uses a webcam to monitor the driver's face, eye movements, head position, and surrounding behaviors in order to identify potential signs of fatigue and distraction.

The project was developed progressively, starting with basic webcam access and face detection, then integrating facial analysis, object detection, and a web-based monitoring dashboard.

## Project Objectives

- Detect and track the driver's face.
- Analyze eye movements using Eye Aspect Ratio (EAR).
- Estimate driver fatigue using PERCLOS.
- Monitor head movements and orientation.
- Detect mobile phone usage.
- Identify potentially distracting behaviors.
- Calculate a driver risk score.
- Display monitoring results through a web dashboard.

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- YOLOv8
- Flask
- HTML / CSS / JavaScript

## Development Stages

1. Webcam Initialization and Testing
2. Face Detection using OpenCV
3. Facial Landmark Detection using MediaPipe Face Mesh
4. Eye Detection and Eye Aspect Ratio (EAR)
5. PERCLOS Calculation
6. Head Pose Estimation
7. Object Detection using YOLOv8
8. Driver Monitoring System Integration
9. Web Dashboard Development

## Project Structure

```text
Driver-Monitoring-System/
│
├── webcam_test.py
├── face_detection.py
├── FaceMesh.py
├── ear_detection.py
├── perclos_headpose.py
├── phone_detection.py
├── dms.py
│
├── dashboard/
│   ├── app.py
│   └── templates/
│       └── index.html
│
├── models/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/chartaouimalak6-oss/Driver-Monitoring-System.git
```

Navigate to the project directory:

```bash
cd Driver-Monitoring-System
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

For webcam testing:

```bash
python webcam_test.py
```

For the integrated DMS:

```bash
python dms.py
```

For the web dashboard:

```bash
python dashboard/app.py
```

## Future Improvements

- Improve personalized eye-closure calibration.
- Enhance fatigue and distraction detection accuracy.
- Optimize real-time processing performance.
- Improve risk assessment and alert mechanisms.
- Explore integration with automotive embedded systems.

## Author

**Malak Chartaoui**

Automotive Software Engineering Student

ENISo – National Engineering School of Sousse, Tunisia
