import pandas as pd

def build_confusion_matrix(Y_true, Y_prediction):
    # converts Y_true to set to make each value unique, then converts it to list and then sorts
    lables = sorted(list(set(Y_true)))

    """
        matrix form of Pandas Dataframe
        0 is initialized throughout matriz
        index(row id) are set to lables(eg. huge, simle...)
        columns(column id) are set to lables(eg. huge, simple...)
    """
    matrix = pd.DataFrame(
        0,
        index=lables,
        columns=lables
    )

    # iterates through Y_true and Y_prediction and incriments matrix accordingly at the location 
    for actual, predicted in zip(Y_true, Y_prediction):
        matrix.loc[actual, predicted] += 1
    
    return matrix