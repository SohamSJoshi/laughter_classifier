import pandas as pd

def split_dataset(df, test_ratio = 0.2):
    # randomly shuffels data and removes index row
    """
        frac defines what fraction of data to return
        if we set frac = 0.25 it will return only 25% of data after shuffeling. similarly frac = 0.50 will return 50% of data
        rest_index(drop = True) drops index column 
    """
    df = df.sample(frac = 1).reset_index(drop = True)

    # drops column Name and Total_score
    df = df.drop(columns = ["Name", "Total_score"], errors="ignore")

    # seperate features and lable(ie. Laugh_Type)
    X = df.drop(columns = ["Laugh_Type"])
    Y = df["Laugh_Type"]

    # calculate split index (in this project I am using 90-10 split)
    split_index = int(len(df) * (1-test_ratio))

    # split features dataset into train and test
    X_train = X[: split_index]
    X_test = X[split_index :]

    # split lable dataset into train and test
    Y_train = Y[: split_index]
    Y_test = Y[split_index :]

    return X_train,X_test,Y_train,Y_test