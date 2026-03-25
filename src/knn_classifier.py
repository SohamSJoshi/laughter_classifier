import numpy as np

class KNNClassifier:

    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.Y_trin = None

    def fit(self, X, Y):
        # initialize training datasets
        self.X_train = X
        self.Y_trin = Y

    def euclidean_distance(self, x1, x2):
        """
            this calculation happens feature wise
            ie.  each feature of x1 minus each feature of x2(eg x1.Huge_A-x2.Huge_A, x1.Huge_B-x2.Huge_B, ....)
            then all this substracted values are squared and added
            finaly we take square root of all this
            This gives the Euclidean distance between the two people.
        """
        return np.sqrt(np.sum((x1 - x2) ** 2))
    
    def predict(self, X):
        predictions = []
        for i in range (len(X)):
            x = X.iloc[i]
            pred = self.predict_single(x)
            predictions.append(pred)

        return predictions
    
    def predict_single(self, x):
        distances = []
        for i in range(len(self.X_train)):
            train_point = self.X_train.iloc[i]
            distance = self.euclidean_distance(x, train_point)
            distances.append(distance)
        
        # get nearest neighbours and store nearest_indices for plotting
        nearest_indices = np.argsort(distances)[:self.k]
        self.last_neighbors = nearest_indices
        # get theit lables
        nearest_lable = self.Y_trin.iloc[nearest_indices]
        # select majority vote
        return nearest_lable.value_counts().idxmax()
