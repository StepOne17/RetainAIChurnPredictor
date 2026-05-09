import pandas as pd
from sqlalchemy import create_engine
import zipfile
import os

zip_path = r'C:\Users\MANIK KAUSHAL\Desktop\CODING\archive.zip'
extract_path = r'C:\Users\MANIK KAUSHAL\Desktop\CODING\archive'


if not os.path.exists(extract_path):
    os.makedirs(extract_path)

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)
    csv_filename = zip_ref.namelist()[0]

csv_full_path = os.path.join(extract_path, csv_filename)
df = pd.read_csv(csv_full_path)

engine = create_engine('postgresql://postgres:SQL_manik17@localhost:4321/MajorProject')

df.to_sql('telco_churn_data', engine, if_exists='replace', index=False)

print("Actual work done! Table 'telco_churn_data' is now live in pgAdmin.")