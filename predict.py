import pickle
import pandas as pd

with open('students_model.pkl','rb')as file:
    model = pickle.load(file)

student = pd.DataFrame({
    'gender':['male'],
    'race/ethnicity':['group C'],
    'parental level of education':["bachelor's degree"],
    'lunch':['standard'],
    'test preparation course':['completed'],
    'math score':[78],
    'reading score':[82]

})

prediction = model.predict(student)
print(f'Predicted writing score: {prediction[0]:.2f}')