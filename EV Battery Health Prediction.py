import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import mean_absolute_error,mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

df=pd.read_csv("Battery_dataset.csv")
X=df.drop(columns=["SOH","RUL","battery_id"])
y=df["SOH"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=RandomForestRegressor(n_estimators=400,max_depth=6,min_samples_leaf=5,min_samples_split=10,random_state=42)
model.fit(X_train,y_train)
pred=model.predict(X_test)

# Feature Importance
importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False).head(5)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

#Feature Importance
importance.sort_values().plot(kind="bar", ax=ax[0])
ax[0].set_title("Top 5 Feature Importance")
ax[0].set_xlabel("Importance")

#Actual vs Predicted graph
ax[1].scatter(y_test, pred)
ax[1].plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()]
)
ax[1].set_title("Actual vs Predicted")
ax[1].set_xlabel("Actual SOH")
ax[1].set_ylabel("Predicted SOH")

plt.tight_layout()
plt.show()


#Calculating Metrics
print("mean absolute error :  ",mean_absolute_error(y_test,pred))
print("mean squared error : ",mean_squared_error(y_test,pred))

train_pred = model.predict(X_train)
print("Train MAE:", mean_absolute_error(y_train, train_pred))
print("Test MAE:", mean_absolute_error(y_test, pred))




# Saving my Model and columns

pickle.dump(model, open("battery_model.pkl", "wb"))
pickle.dump(X.columns, open("battery_columns.pkl", "wb"))
print("|| MODEL SAVED ||")