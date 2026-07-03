import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt

df= pd.read_csv("archive.zip")
#print(df.head)

#print(df.isnull().sum())

#print(df.columns)
#print(df.dtypes) 

df.drop("ID",axis=1, inplace=True)


num_cols = df.select_dtypes(include=['int64','float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

#print(num_cols)
# print(cat_cols)

corr = df[num_cols].corr()
corr["Price_in_Lakhs"].sort_values(ascending=False)

#print(corr)
# plt.figure(figsize=(10,8))
# sns.heatmap(df[num_cols].corr())
# plt.show()

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
for col in cat_cols:
    df[col]=le.fit_transform(df[col])

# importance = pd.DataFrame({"Feature": X.columns,"Importance": model.feature_importances_})

# importance = importance.sort_values(by="Importance",ascending=False)

# print(importance)
# #  top_features = importance.head(10)

# # print(top_features)
# from sklearn.feature_selection import SelectKBest, f_regression

# selector = SelectKBest(score_func=f_regression, k=10)

# X_new = selector.fit_transform(X, y)

# selected_features = X.columns[selector.get_support()]

# print(selected_features)

X = df[['Size_in_SqFt','BHK','City','Property_Type']]
y = df['Price_in_Lakhs']

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

from  xgboost import XGBRegressor
model = XGBRegressor(n_estimators=100,random_state=42)

model.fit(X_train,y_train)

y_pred=model.predict(X_test)

# from sklearn.metrics import mean_squared_error,r2_score
# mse = mean_squared_error(y_test,y_pred)
# r2 = r2_score(y_test,y_pred)

# print(mse)
# print(r2)


import joblib
joblib.dump(model,"house_price_model.pkl",compress=3)


