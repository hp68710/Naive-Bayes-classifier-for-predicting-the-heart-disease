"""
Heart Disease Prediction using Naive Bayes Classifier
----------------------------------------------------
This module implements a Naive Bayesian classifier to predict
whether a patient has heart disease based on:
    - Cholesterol level
    - Maximum heart rate (MaxHR)
    - Resting blood pressure (RestingBP)
"""

import pandas as pd
import numpy as np
import math


def gaussian_prob(x, mu, std):
    """
    Compute the Gaussian probability density for a given value.

    Parameters:
        x (float): Observed value
        mu (float): Mean of the distribution
        std (float): Standard deviation of the distribution

    Returns:
        float: Probability density for the given value
    """
    return (1 / (2 * math.pi * std)) * math.exp((-(x - mu) ** 2) / (2 * (std ** 2)))


def bayesian_classifier(heart_disease, collected_data, given_data):
    """
    Naive Bayes classifier for predicting heart disease.

    Parameters:
        heart_disease (list): Target values (0 = No Disease, 1 = Disease)
        collected_data (list): Feature data grouped by class
            Format: [ [cholesterol_by_class], [max_hr_by_class], [resting_bp_by_class] ]
        given_data (list): Observed feature values [cholesterol, max_hr, resting_bp]

    Returns:
        list: Log-probabilities for each class [No Disease, Disease]
    """

    # Prior probabilities: P(Class=0) and P(Class=1)
    prior = [heart_disease.count(0) / len(heart_disease),
             heart_disease.count(1) / len(heart_disease)]
    log_prior = np.log10(prior)

    # Likelihoods: product of Gaussian probabilities for each feature
    likelihoods = [
        gaussian_prob(given_data[0], np.mean(collected_data[0][0]), np.std(collected_data[0][0])) *
        gaussian_prob(given_data[1], np.mean(collected_data[1][0]), np.std(collected_data[1][0])) *
        gaussian_prob(given_data[2], np.mean(collected_data[2][0]), np.std(collected_data[2][0])),
        gaussian_prob(given_data[0], np.mean(collected_data[0][1]), np.std(collected_data[0][1])) *
        gaussian_prob(given_data[1], np.mean(collected_data[1][1]), np.std(collected_data[1][1])) *
        gaussian_prob(given_data[2], np.mean(collected_data[2][1]), np.std(collected_data[2][1]))
    ]

    log_likelihoods = np.log10(likelihoods)

    # Posterior: log(Prior) + log(Likelihood)
    result = [(log_likelihoods[0] + log_prior[0]), (log_likelihoods[1] + log_prior[1])]
    return result


if __name__ == '__main__':
    # Load dataset
    path = "data/heart.csv"
    file = pd.read_csv(path)

    # Target data
    heart_disease = list(file["HeartDisease"])

    # Feature data
    cholesterol_data = list(file["Cholesterol"])
    max_hr_data = list(file["MaxHR"])
    resting_bp_data = list(file["RestingBP"])

    cholesterol = [[], []]
    max_hr = [[], []]
    resting_bp = [[], []]

    # Split features into classes (0 = No disease, 1 = Disease)
    for i in range(len(heart_disease)):
        if heart_disease[i] == 0:
            cholesterol[0].append(cholesterol_data[i])
            max_hr[0].append(max_hr_data[i])
            resting_bp[0].append(resting_bp_data[i])
        else:
            cholesterol[1].append(cholesterol_data[i])
            max_hr[1].append(max_hr_data[i])
            resting_bp[1].append(resting_bp_data[i])

    collected_data = [cholesterol, max_hr, resting_bp]

    # Example prediction
    given_cholesterol = 248
    given_max_hr = 125
    given_resting_bp = 100
    given_data = [given_cholesterol, given_max_hr, given_resting_bp]

    print("Given Data:\nCholesterol: {}\nMaxHR: {}\nRestingBP: {}\n".format(
        given_data[0], given_data[1], given_data[2]))

    result = bayesian_classifier(heart_disease, collected_data, given_data)

    # Interpret results
    if result[0] > result[1]:
        print("Prediction: No Heart Disease")
    else:
        print("Prediction: Heart Disease Detected")
