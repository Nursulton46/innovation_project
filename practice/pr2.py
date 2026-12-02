import pandas as pd

df1 = pd.read_csv('./outputs/step1/wave_energy_patents.csv')
df2 = pd.read_csv('./outputs/step1/TLS201.csv')
df3 = pd.read_csv('./outputs/step1/TLS206.csv')
df4 = pd.read_csv('./outputs/step1/TLS207.csv')
df5 = pd.read_csv('./outputs/step1/TLS209.csv')
df6 = pd.read_csv('./outputs/step1/TLS212.csv')
df7 = pd.read_csv('./outputs/step1/TLS211_publications.csv')
df8 = pd.read_csv('./outputs/step1/TLS214.csv')
df9 = pd.read_csv('./outputs/step1/TLS215.csv')
df10 = pd.read_csv('./outputs/step1/TLS230.csv')
df11 = pd.read_csv('./outputs/step1/TLS901.csv')
df12 = pd.read_csv('./outputs/step1/export_summary.csv')

arr = [df1, df2, df3, df12, df11, df6, df7, df8, df9, df10, df4, df5]

# for i in arr:
#     print(i.columns)

mask1 = df4['applt_seq_nr'] == 0

person_ids = df4.loc[mask1, 'person_id']

mask = df3['person_id'].isin(person_ids)

mask2= df3['nuts'].notna()

print(df3[mask2].loc[mask, 'person_name'].head(20))





