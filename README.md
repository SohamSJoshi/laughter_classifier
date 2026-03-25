# Laughter Type Classifier

This project predicts the type of laughter using machine learning.

The classifier uses a custom implementation of the K-Nearest Neighbours (KNN) algorithm to classify laughter into categories based on facial expression features.

## Features

- Custom KNN algorithm implementation
- Feature engineering from raw laughter data
- Min-Max scaling for normalization
- Confusion matrix evaluation
- Visualization of nearest neighbours

## Dataset

The dataset contains facial expression scores:

- Huge_A
- Huge_B
- Simple_A
- Simple_B
- Smile_A
- Smile_B

Feature engineering is used to create:

Huge_score  
Simple_score  
Smile_score

## Model

Algorithm used:

K-Nearest Neighbours (KNN)

The model finds the closest training samples to classify a new laughter input.

## How to Run

Install dependencies:

pip install -r requirements.txt

Run the project:

python main.py

## Author

Soham Joshi