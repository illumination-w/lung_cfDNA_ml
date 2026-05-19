import pandas as pd

protein = pd.read_csv("data/external/cancerseek/processed/protein_markers.csv")
mutation = pd.read_csv("data/external/cancerseek/processed/mutation_scores.csv")
clinical = pd.read_csv("data/external/cancerseek/processed/clinical_info.csv")

print("protein:", protein.shape)
print("mutation:", mutation.shape)
print("clinical:", clinical.shape)

print("protein labels:")
print(protein["label"].value_counts())

print("mutation labels:")
print(mutation["label"].value_counts())

print("clinical labels:")
print(clinical["label"].value_counts())

common = set(protein["sample_id"]) & set(mutation["sample_id"]) & set(clinical["sample_id"])
print("common samples:", len(common))