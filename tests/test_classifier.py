"""
Unit tests for Heart Disease Naive Bayes Classifier
"""

import pytest
from src.heart_disease_classifier import bayesian_classifier

def test_classifier_shape():
    # Dummy test with minimal data
    price = [0, 1]
    cholesterol = [[200], [250]]
    max_hr = [[150], [120]]
    resting_bp = [[80], [100]]
    collected_data = [cholesterol, max_hr, resting_bp]
    given_data = [220, 130, 90]
    result = bayesian_classifier(price, collected_data, given_data)
    assert len(result) == 2
