from src.load_data import load_data, inspect_data
from src.feature_engineering import engineering_features
from src.train_test_split import split_dataset
from src.minmax_scaller import MinMaxScaller
from src.knn_classifier import KNNClassifier
from src.confusion_matrix import build_confusion_matrix
from src.predict_user_input import get_user_input, engineer_input_features
from src.visualize_knn import visualize_knn

path = "data/laughter_dataset.csv"

# loading csv
df = load_data(path)

# engineering features like aggrigation and ratio
df = engineering_features(df)

inspect_data(df)

# split dataset into traing and test dataset
X_train, X_test, Y_train, Y_test = split_dataset(df)
print("Train-Test split dataset lengthes:")
print(len(X_train))
print(len(X_test))

# scaling down scores to fit between 0-1
scaler = MinMaxScaller()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test) # here we are only transforming test dataset without considering its values in fit so that data from test is not exposed to module. 
print(X_train.head())

# apply KNN algorithm to predict laughter type of test dataset and calculate accuracy and confusion matrix
knn = KNNClassifier(k=3)
knn.fit(X_train, Y_train)
predictions = knn.predict(X_test)

# calculate accuracy and confusion matrix
correct = sum(predictions == Y_test.values)
accuracy = (correct / len(Y_test)) * 100
print("Accuracy:", accuracy, "%")

# build confusion matrix
confustion_matrix = build_confusion_matrix(Y_test.values, predictions)
print(confustion_matrix)

# predict laughter type of user input and visualize it in KNN graph
user_df = get_user_input()
user_df = engineer_input_features(user_df)
user_scaled = scaler.transform(user_df)
user_prediction = knn.predict(user_scaled)
print("Predicted Laughter Type: ", user_prediction[0])

# visualize KNN graph with user input and its neighbors
# here we are scaling down 11 dimensions in just 2 dimensions of Huge_score and Smile_score for visualization purpose as we can not visualize in 11 dimensions and these two features are most important features for KNN as they have highest variance among all features.
visualize_knn(X_train, Y_train, user_scaled.iloc[0], knn.last_neighbors)

