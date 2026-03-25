import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
import math

df = pd.read_csv("insurance.csv")

def sigmoid(x):
    return math.exp(-x)
sigmoid(18)

def prediction_function(age,affordability):
    weighted_sum=coef[0]*age + coef[1]*affordability + intercept
