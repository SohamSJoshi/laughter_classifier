import pandas as pd

# feature engineering is a very important step in AI ML. It ultimately affects model performance.
def engineering_features(df):
    """
     calculates score by adding respective raw features to be used in KNN
     here all A's are score of lips streached and B's are amount of mouth opened 
    """
    df["Huge_score"] = df["Huge_A"] + df["Huge_B"]
    df["Smile_score"] = df["Smile_A"] + df["Smile_B"]
    df["Simple_score"] = df["Simple_A"] + df["Simple_B"]

    # calculate total score to further calculate the ratios 
    df["Total_score"] = (
        df["Huge_score"] +
        df["Smile_score"] +
        df["Simple_score"]
    )

    # ratios for further use in KNN
    df["Huge_ratio"] = df["Huge_score"] / df["Total_score"]
    df["Smile_ratio"] = df["Smile_score"] / df["Total_score"]
    """ 
    not creating feature of "Simple_ratio" as it can be calculated 
    Huge_ratio + Smile_ratio + Simple_ratio = 1
    so we can calculate Simple_ratio by substracting other ratios from 1
    this will reduse unnecessary extra features
    """

    return df