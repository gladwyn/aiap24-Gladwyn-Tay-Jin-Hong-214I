import connect
from sklearn.linear_model import LinearRegression,Ridge, Lasso
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor
from sklearn import ensemble
from sklearn.svm import SVR
import preprocessing

df_feedback, df_delivery = connect.df_feedback, connect.df_delivery
X_train, X_test, y_train, y_test = preprocessing.split_test(df_feedback, df_delivery)
lm = LinearRegression()
lm.fit(X_train,y_train)
mae_train = mean_absolute_error(y_train,lm.predict(X_train))
mae_test = mean_absolute_error(y_test,lm.predict(X_test))
print(f"MAE for Linear Regression on Training Set: {mae_train}")
print(f"MAE for Linear Regression on Test Set: {mae_test}")

dt_reg = DecisionTreeRegressor(random_state=7)
dt_reg.fit(X_train,y_train)
mae_tree_train = mean_absolute_error(y_train,dt_reg.predict(X_train))
mae_tree_test = mean_absolute_error(y_test,dt_reg.predict(X_test))
print(f"MAE for Decision Tree on Training Set: {mae_tree_train}")
print(f"MAE for Decision Tree on Test Set: {mae_tree_test}")

gradient_boosting = ensemble.GradientBoostingRegressor(random_state = 7)
gradient_boosting.fit(X_train,y_train)
mae_gradient_train = mean_absolute_error(y_train,gradient_boosting.predict(X_train))
mae_gradient_test = mean_absolute_error(y_test,gradient_boosting.predict(X_test))
print(f"MAE for Gradient Boosting on Training Set: {mae_gradient_train}")
print(f"MAE for Gradient Boosting on Test Set: {mae_gradient_test}")

randomforest = ensemble.RandomForestRegressor(random_state = 7)
randomforest.fit(X_train,y_train)
mae_randomforest_train = mean_absolute_error(y_train,randomforest.predict(X_train))
mae_randomforest_test = mean_absolute_error(y_test,randomforest.predict(X_test))
print(f"MAE for Random Forest on Training Set: {mae_randomforest_train}")
print(f"MAE for Random Forest on Test Set: {mae_randomforest_test}")

svr = SVR(epsilon=0.5)
svr.fit(X_train, y_train)
mae_svr_train = mean_absolute_error(y_train,svr.predict(X_train))
mae_svr_test = mean_absolute_error(y_test,svr.predict(X_test))
print(f"MAE for SVR on Training Set: {mae_svr_train}")
print(f"MAE for SVR on Test Set: {mae_svr_test}")

ridge = Ridge(alpha = 10)
ridge.fit(X_train,y_train)
mae_ridge_train = mean_absolute_error(y_train,ridge.predict(X_train))
mae_ridge_test = mean_absolute_error(y_test,ridge.predict(X_test))
print(f"MAE for Ridge Regression on Training Set: {mae_ridge_train}")
print(f"MAE for Ridge Regression on Test Set: {mae_ridge_test}")

lasso = Lasso(alpha = 10)
lasso.fit(X_train,y_train)
mae_lasso_train = mean_absolute_error(y_train,lasso.predict(X_train))
mae_lasso_test = mean_absolute_error(y_test,lasso.predict(X_test))
print(f"MAE for Lasso Regression on Training Set: {mae_lasso_train}")
print(f"MAE for Lasso Regression on Test Set: {mae_lasso_test}")
