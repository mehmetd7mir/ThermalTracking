# ThermalTracking

YOLOv8 based detection and tracking of aerial targets in thermal imagery.

This project is for detecting and classifying drones, planes, helicopters, and birds in thermal images using deep learning.

![Sample Detection](results/sample_predictions/train_batch0.jpg)

## Overview

In this project, we created a custom dataset by combining and cleaning a few public thermal datasets to build a general aerial target detection model. 

- **Classes**: Drone, Plane, Helicopter, Bird
- **Dataset**: ~80k images
- **Model**: YOLOv8m
- **Tracking**: BoTSORT

## Project Structure

```
ThermalTracking/
├── src/                    # Source code
├── app.py                  # Gradio web demo
├── configs/                # Configuration files
└── results/                # Training results
```

## Quick Start

### Install

```bash
git clone https://github.com/mehmetd7mir/ThermalTracking.git
cd ThermalTracking

pip install -r requirements.txt
```

### Run

Run inference on an image:
```bash
python src/inference/detect.py --source image.jpg --weights best.pt
```

For the web demo:
```bash
python app.py
```

## Features
- Object detection in thermal images
- Basic tracking (BoTSORT)
- Line counting (Analytics)

## Contact
Mehmet Demir - [@mehmetd7mir](https://github.com/mehmetd7mir)
