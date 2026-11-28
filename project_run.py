# Sabse pehle terminal open krna he fir ye paste krna he
# .\venv_pygame\Scripts\python.exe app.py
# Terminal mein ye address dikhega:
# http://127.0.0.1:5000
# Chrome open karke ye address enter karo:


# Is code se Terminal me Total Samples batayega
# .\venv_pygame\Scripts\python.exe -c "import pandas as pd; df=pd.read_csv('dataset_checked.csv'); print('Total Samples:',len(df)); print('\nLabels:'); print(df['label'].value_counts()); print('\nAverage Features:'); print(df.groupby('label')[['EAR','MAR','eye_closed_duration','mouth_open_duration']].mean().round(3))"

# Is code se Accuracy Ayegi
# .\venv_pygame\Scripts\python.exe train_model.py