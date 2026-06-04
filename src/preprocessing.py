import connect
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

df_feedback,df_delivery = connect.df_feedback,connect.df_delivery

def clean(df_feedback,df_delivery):
    delivery_list = ["parcel_category","vehicle_type","branch"]
    for col in delivery_list:
       df_delivery[col] = df_delivery[col].str.upper()
    merged_df = pd.merge(df_feedback,df_delivery, on='delivery_id', how='inner')
    df = merged_df.loc[:, ~merged_df.columns.str.contains('id')]
    df = df.drop('recipient_postal_code', axis=1)
    df = df.dropna().select_dtypes(exclude=['object', 'category'])
    return df
def feature_engineering(df_feedback,df_delivery):
    df = clean(df_feedback,df_delivery)
    return df
def split_test():
    df = feature_engineering(df_feedback,df_delivery)
    df_clean = df.dropna().select_dtypes(exclude=['object', 'category'])
    column_list = df_clean .columns.drop('rating').tolist()
    X = df_clean[column_list]
    y = df_clean['rating']    
    X_train, X_test, y_train,y_test = train_test_split(X,y,train_size=0.7,random_state=42)
    return X_train, X_test, y_train,y_test
