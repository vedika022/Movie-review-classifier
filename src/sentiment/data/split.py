from sklearn.model_selection import train_test_split
import pandas as pd 

def split_data(df):

    # X = df['review'].values
    # y = df['sentiment'].values

    # return train_test_split(
    #     X,
    #     y,
    #     test_size=0.2,
    #     random_state=42,
    #     stratify=y
    # )

    
    X_train = df.loc[:25000, 'review'].values
    y_train = df.loc[:25000, 'sentiment'].values
    X_test = df.loc[25000:, 'review'].values
    y_test = df.loc[25000:, 'sentiment'].values

    return X_train, y_train, X_test, y_test

# def split_data(df):
#     X = df.iloc[100:200]['review'].values
#     y = df.iloc[100:200]['sentiment'].values

#     return train_test_split(
#         X,
#         y,
#         test_size=0.2,
#         random_state=42,
#         stratify=y
#     )