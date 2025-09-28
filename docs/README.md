# Heart Disease Prediction using Naive Bayes

This project implements a **Naive Bayesian Classifier** to predict whether a patient has heart disease based on medical features such as cholesterol level, maximum heart rate (MaxHR), and resting blood pressure.

## 🔹 What is Naive Bayes?

Naive Bayes is a **probabilistic machine learning algorithm** based on Bayes' Theorem. It assumes that all features are **independent** (which is the "naive" assumption). Despite this simplification, Naive Bayes often performs very well in practice.

Bayes’ Theorem:

P(Class | Features) = ( P(Features | Class) * P(Class) ) / P(Features)

Where:
- P(Class) is the **prior probability** of a class (disease/no disease).
- P(Features | Class) is the **likelihood** of observing the features given the class.
- P(Features) is the **evidence** (probability of observing the features overall).
- P(Class | Features) is the **posterior probability**, which we maximize to classify.

In this project:
- Features: Cholesterol, MaxHR, RestingBP
- Classes: 0 (No Heart Disease), 1 (Heart Disease)

We use a **Gaussian distribution** to model continuous features.

## Repository Structure

- `src/` → Core source code (classifier & main script)
- `tests/` → Unit tests for the classifier
- `docs/` → Documentation (setup, usage, explanation)
- `data/` → Dataset (`heart.csv`)

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the main script:
   ```bash
   python src/heart_disease_classifier.py
   ```

3. Run tests:
   ```bash
   pytest tests/
   ```

