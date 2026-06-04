import connect
import pandas as pd

df_feedback,df_delivery = connect.df_feedback,connect.df_delivery

merged_df = pd.merge(df_feedback,df_delivery, on='delivery_id', how='inner')
merged_df


# import connect
# import pandas as pd
# df = 

# def clean(df):
#   # replace categorical values
#   null_like = ['nan', 'None', '', 'Na','Unknown']
#   df['CustomerType'] = df['CustomerType'].replace(null_like, 'Other')
#   df['CustomerType'] = df['CustomerType'].str.upper()# returning  and Returning is the same thing
#   # Replace negative values 
#   cols = ['SpecialDayProximity', 'ExitRate', 'PageValue', 'BounceRate', 'ProductPageTime', 'GeographicRegion']
#   df[cols] = df[cols].apply(lambda x: x.abs())
#   # replace  numberical column with median/mode
#   df['SpecialDayProximity'] = df['SpecialDayProximity'].fillna(df['SpecialDayProximity'].mode()[0])
#   df['ExitRate'] = df['ExitRate'].fillna(df['ExitRate'].mean())
#   df['TrafficSource'] = df['TrafficSource'].fillna(df['TrafficSource'].mode()[0])
#   df['PageValue'] = df['PageValue'].fillna(df['PageValue'].median())
#   df['ProductPageTime'] = df['ProductPageTime'].fillna(df['ProductPageTime'].median())
#   return df

# def feature_engineering(df):
#   #one -hot encoding
#   df_encoded = pd.get_dummies(df, columns=['CustomerType'])
#   return df_encoded
# print("dataset after cleaning")
# df = clean(df)
# df_encoded = feature_engineering(df)
# print(df_encoded.head())
