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
    df_delivery['vehicle_type'] = df_delivery['vehicle_type'].str.strip()
    df_delivery['branch'] = df_delivery['branch'].str.strip()
    df_delivery['branch'] = df_delivery['branch'].replace(branch_mapping)
    df_delivery['parcel_category'] = df_delivery['parcel_category'].replace(parcel_mapping)
    for col in delivery_list:
       df_delivery[col] = df_delivery[col].str.upper()
    merged_df = pd.merge(df_delivery,df_feedback, on='delivery_id', how='left')

    df = merged_df.loc[:, ~merged_df.columns.str.contains('id')]
    # Drop feedback date column if present
    df = df.drop('feedback_datetime', axis=1, errors='ignore')

    # Drop rows where rating is NA
    if 'rating' in df.columns:
        df = df.dropna(subset=['rating'])
    cat_cols_to_fill = ['payment_method','vehicle_type']
    for col in  cat_cols_to_fill :
            df[col] = df[col].fillna(df[col].mode()[0])
    num_cols_to_fill = ['parcel_weight_kg','parcel_value_sgd','num_stops_on_route','driver_experience_months']
    for col in  num_cols_to_fill :
        df[col] = df[col].apply(pd.to_numeric, errors='coerce')
        df[col] = df[col].fillna(df[col].mean())
    df = df.drop('recipient_postal_code', axis=1, errors='ignore')
    df = df.drop('comment', axis=1, errors='ignore')
    return df

def one_hot_encode(df):
    encode_list = ['parcel_category', 'vehicle_type', 'branch', 'delivery_priority','payment_method']
    df = pd.get_dummies(df, columns=encode_list, dtype=int)
    return df

def feature_engineering(df_feedback, df_delivery):
    df = clean(df_feedback, df_delivery)
    df = df.drop(df.columns[df.columns.str.contains('datetime', case=False)], axis=1)
    df = one_hot_encode(df)
    return df

def split_test(df_feedback, df_delivery):
    df = feature_engineering(df_feedback, df_delivery)
    X = df.drop(['rating'], axis=1)
    y = df['rating']
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=42)
    return X_train, X_test, y_train, y_test