import kagglehub
from kagglehub import KaggleDatasetAdapter

dataset_handle = "harrimansaragih/dummy-advertising-and-sales-data"

df = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    handle=dataset_handle,
    path="Dummy Data HSS.csv"
)

print("Données chargées ")
print(df.head())
print(df.info())
