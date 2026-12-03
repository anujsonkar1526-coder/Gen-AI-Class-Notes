import pandas as pd

path = "sample.pdf/student_marks_100.xlsx"

df = pd.read_excel(path, engine="openpyxl")

print(df)

print(dir(pd))