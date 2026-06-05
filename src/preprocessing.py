import connect
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np



def clean(df_feedback,df_delivery):
    delivery_list = ["parcel_category","vehicle_type","branch"]
    branch_mapping = {
        'Noth': 'North',
        'Cnetral': 'Central',
    }
    parcel_mapping = {
        'over-sized': 'oversized',
        'Fragile ': 'fragile',
        'refrig.':'refrigerated'
    }
    df_delivery['branch'] = df_delivery['branch'].replace(branch_mapping)
    df_delivery['parcel_category'] = df_delivery['parcel_category'].replace(parcel_mapping)
    for col in delivery_list:
       df_delivery[col] = df_delivery[col].str.upper()
    merged_df = pd.merge(df_feedback,df_delivery, on='delivery_id', how='inner')
    df = merged_df.loc[:, ~merged_df.columns.str.contains('id')]
    df = df.drop('recipient_postal_code', axis=1)
    return df


def one_hot_encode(df, drop_first=True):
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if not categorical_cols:
        return df
    return pd.get_dummies(df, columns=categorical_cols, drop_first=drop_first)


def feature_engineering(df_feedback, df_delivery):
    df = clean(df_feedback, df_delivery)
    df = df.dropna()
    df = one_hot_encode(df, drop_first=True)
    return df

def split_test(df_feedback, df_delivery):
    df = feature_engineering(df_feedback, df_delivery)
    X = df.drop('rating', axis=1)
    y = df['rating']
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=42)
    return X_train, X_test, y_train, y_test