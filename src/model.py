import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge, RidgeCV, Lasso
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor
from sklearn import ensemble
from sklearn.svm import SVR
from sklearn.preprocessing import PolynomialFeatures


# import sqlite to read db file
import sqlite3
import pandas as pd
import numpy as np
# data file sources
db_file = 'data/online_shopping.db'
# Create a SQL connection
conn = sqlite3.connect(db_file)
# SQL query
query = "SELECT * FROM online_shopping"
# Read the data into a DataFrame
df = pd.read_sql_query(query, conn)

print("connected to db")

print("dataset")
print(df.head())
conn.close()

df = pd.read_sql_query(query, conn)

print("connected to db")

print("dataset")
print(df.head())
conn.close()
#just default 1st

X = df[['screen_size', 'harddisk','ram','cpu_speed', 'rating']]
# 'brand', 'color','cpu','OS','special_features','graphics_coprocessor','graphics' is categorical
y = df['price']

X_train, X_test, y_train,y_test = train_test_split(X,y,train_size=0.7,random_state=7)
lm = LinearRegression()
lm.fit(X_train,y_train)
mae_train = mean_absolute_error(y_train,lm.predict(X_train))
mae_test = mean_absolute_error(y_test,lm.predict(X_test))

dt_reg = DecisionTreeRegressor(random_state=7)
dt_reg.fit(X_train,y_train)
mae_tree_train = mean_absolute_error(y_train,dt_reg.predict(X_train))
mae_tree_test = mean_absolute_error(y_test,dt_reg.predict(X_test))

gradient_boosting = ensemble.GradientBoostingRegressor(random_state = 7)
gradient_boosting.fit(X_train,y_train)
mae_gradient_train = mean_absolute_error(y_train,gradient_boosting.predict(X_train))
mae_gradient_test = mean_absolute_error(y_test,gradient_boosting.predict(X_test))

randomforest = ensemble.RandomForestRegressor(random_state = 7)
randomforest.fit(X_train,y_train)
mae_randomforest_train = mean_absolute_error(y_train,randomforest.predict(X_train))
mae_randomforest_test = mean_absolute_error(y_test,randomforest.predict(X_test))

svr = SVR(epsilon=0.5)
svr.fit(X_train, y_train)
mae_svr_train = mean_absolute_error(y_train,svr.predict(X_train))
mae_svr_test = mean_absolute_error(y_test,svr.predict(X_test))

ridge = Ridge(alpha = 10)
ridge.fit(X_train,y_train)
mae_ridge_train = mean_absolute_error(y_train,ridge.predict(X_train))
mae_ridge_test = mean_absolute_error(y_test,ridge.predict(X_test))

lasso = Lasso(alpha = 10)
lasso.fit(X_train,y_train)
mae_lasso_train = mean_absolute_error(y_train,lasso.predict(X_train))
mae_lasso_test = mean_absolute_error(y_test,lasso.predict(X_test))
