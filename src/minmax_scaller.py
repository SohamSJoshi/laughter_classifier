import pandas as pd

class MinMaxScaller:

    def __init__(self):
        self.min_vals = None
        self.max_vals = None

    # learns min and max val of every row training dataset
    def fit(self, X):
        self.min_vals = X.min()
        self.max_vals = X.max()

    # scales rows of dataset to 0-1
    """
        we are scaling down data to 0-1 because
        we already have ratios within 0-1 bound
        now consider if Huge_score = 9
        this leads to large difference in values of Scores and respective Ratios
        as KNN plots each entry into multy-dimensional graph we scale down the score to avoide large variance in dimension  
    """
    def transform(self, X):
        return (X - self.min_vals)/(self.max_vals - self.min_vals)
    
    # learn + scalling training data
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
