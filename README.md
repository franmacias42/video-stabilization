# Video Stabilization

## Description

This project is about implementing a basic video stabilization algorithm using Python.

The main goal is to detect camera movement between images and correct it.

## Features

The prototype includes:

- Harris corner detection.
- Feature matching between two images.
- Camera movement estimation.
- Motion compensation.

## Technologies

- Python 3.11
- NumPy
- Matplotlib
- Pillow

## Project Structure

```text
video-stabilization/
│
├── feature_detection.py
├── feature_matching.py
├── stabilization.py
├── main.py
│
└── test_images/
    └── landscape.jpg
```

## Installation

Install the required libraries:

```bash
pip install numpy matplotlib pillow
```

## Run the Project

Run the main file:

```bash
python main.py
```

The program uses a landscape image to test the algorithm. It creates a second image with a small movement, detects the movement and corrects it.

## Current Status

The basic prototype is working and has been tested with generated images and a real photograph.

Video processing and full video stabilization will be implemented in the next steps.