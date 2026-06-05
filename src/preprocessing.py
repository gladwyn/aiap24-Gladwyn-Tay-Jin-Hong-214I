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
    merged_df = pd.merge(df_delivery,df_feedback, on='delivery_id', how='left')

    df = merged_df.loc[:, ~merged_df.columns.str.contains('id')]
    # Drop feedback date column if present
    df = df.drop('feedback_datetime', axis=1, errors='ignore')

    # Drop rows where rating is NA
    if 'rating' in df.columns:
        df = df.dropna(subset=['rating'])

    # Drop payment_method column if present
    df = df.drop('payment_method', axis=1, errors='ignore')

    # Fill missing vehicle_type with its mode
    if 'vehicle_type' in df.columns:
        modes = df['vehicle_type'].mode()
        if not modes.empty:
            df['vehicle_type'] = df['vehicle_type'].fillna(modes[0])

    # Fill numeric columns (except comment and postal-related) with mean
    exclude_mask = df.columns.str.contains('comment|postal', case=False)
    exclude_cols = df.columns[exclude_mask].tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols_to_fill = [c for c in num_cols if c not in exclude_cols]
    if num_cols_to_fill:
        df[num_cols_to_fill] = df[num_cols_to_fill].fillna(df[num_cols_to_fill].mean())

    # Keep original behavior: drop recipient postal code if present
    df = df.drop('recipient_postal_code', axis=1, errors='ignore')

    
    return df

def one_hot_encode(df, drop_first=True):
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    if not categorical_cols:
        return df
    return pd.get_dummies(df, columns=categorical_cols, drop_first=drop_first)


def feature_engineering(df_feedback, df_delivery):
    df = clean(df_feedback, df_delivery)
    df = df.drop(df.columns[df.columns.str.contains('datetime', case=False)], axis=1)
    df = one_hot_encode(df, drop_first=True)
    return df

def split_test(df_feedback, df_delivery):
    df = feature_engineering(df_feedback, df_delivery)
    X = df.drop(['rating'], axis=1)
    y = df['rating']
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=42)
    return X_train, X_test, y_train, y_test