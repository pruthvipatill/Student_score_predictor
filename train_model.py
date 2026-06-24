import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv('StudentsPerformance.csv')


x = df.drop('writing score',axis = 1)

y = df['writing score']

categorical_features= [
    'gender',
    'race/ethnicity',
    'parental level of education',
    'lunch',
    'test preparation course'
]

preprocessor = ColumnTransformer(
    transformers = [
        (
        'cat',
        OneHotEncoder(handle_unknown = 'ignore'),
        categorical_features
        )
    ],
    remainder = 'passthrough'
)

model = Pipeline([
    ('preprocessor',preprocessor),
    ('regressor',LinearRegression())
])

X_train,X_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

model.fit(X_train,y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test,predictions)
r2 = r2_score(y_test,predictions)

print('Model Performance')
print('--------------')
print(f'MAE:{mae:2f}')
print(f'R2 score:{r2:2f}')

with open('students_model.pkl','wb')as file:
    pickle.dump(model,file)

print('Model saved as student_model.pkl')