import pandas as pd

def get_user_input():
    print("Enter laughter feature value:")

    huge_a = float(input("Huge_A: "))
    huge_b = float(input("Huge_B: "))
    smile_a = float(input("Smile_A: "))
    smile_b = float(input("Smile_B: "))
    simple_a = float(input("Simple_A: "))
    simple_b = float(input("Simple_B: "))

    data = {
        "Huge_A": huge_a,
        "Huge_B": huge_b,
        "Smile_A": smile_a,
        "Smile_B": smile_b,
        "Simple_A": simple_a,
        "Simple_B": simple_b
    }

    df = pd.DataFrame([data])

    return df

def engineer_input_features(df):

    df["Huge_score"] = df["Huge_A"] + df["Huge_B"]
    df["Smile_score"] = df["Smile_A"] + df["Smile_B"]
    df["Simple_score"] = df["Simple_A"] + df["Simple_B"]

    df["Huge_ratio"] = df["Huge_A"] / (df["Huge_B"] + 1e-5)
    df["Smile_ratio"] = df["Smile_A"] / (df["Smile_B"] + 1e-5)

    return df