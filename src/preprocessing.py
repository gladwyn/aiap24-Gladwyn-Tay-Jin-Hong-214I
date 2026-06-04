import connect
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

df_feedback,df_delivery = connect.df_feedback,connect.df_delivery

merged_df = pd.merge(df_feedback,df_delivery, on='delivery_id', how='inner')
df = merged_df.loc[:, ~merged_df.columns.str.contains('id')]

print(df.shape)
def clean(df):
    null_like = ['nan', 'None', '', 'Na','Unknown']
    
    ...
def feature_engineering(df):
    clean(df)
    ...

df_clean = df.dropna().select_dtypes(exclude=['object', 'category'])
column_list = df_clean .columns.drop('rating').tolist()

X = df_clean[column_list]
y = df_clean['rating']    

X_train, X_test, y_train,y_test = train_test_split(X,y,train_size=0.7,random_state=42)
