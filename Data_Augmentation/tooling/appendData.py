

import pandas as pd 

# Load base data
data_base = pd.read_csv("../artifacts/data/subtask1/train/eng.csv")

# Load augmented data
data_polarized = pd.read_csv("output_eng_moonshotai_kimi-k2-instruct.csv")
data_not_polarized = pd.read_csv("output_eng_qwen_qwen3-32b_nonpolarized.csv")
#output_eng_qwen_qwen3-32b_nonpolarized.csv
# Set polarization labels
data_polarized['polarization'] = 1
data_not_polarized['polarization'] = 0

# Generate IDs
data_polarized['id'] = "augmented_polarized_" + data_polarized.index.astype(str)
data_not_polarized['id'] = "augmented_not_polarized_" + data_not_polarized.index.astype(str)

# Ensure all dataframes have the same column order: id, text, polarization
data_base = data_base[['id', 'text', 'polarization']]
data_polarized = data_polarized[['id', 'text', 'polarization']]
data_not_polarized = data_not_polarized[['id', 'text', 'polarization']]

# Combine all data
combined_data = pd.concat([data_base, data_polarized, data_not_polarized], ignore_index=True)

# Save to CSV
output_file = "../artifacts/data/subtask1/train/eng_augmented_pol_and_notpolarized.csv"
combined_data.to_csv(output_file, index=False)

print(f"Combined data saved to: {output_file}")
print(f"Total rows: {len(combined_data)}")
print(f"  - Base data: {len(data_base)}")
print(f"  - Augmented polarized: {len(data_polarized)}")
print(f"  - Augmented non-polarized: {len(data_not_polarized)}")
print(f"\nPolarization distribution:")
print(combined_data['polarization'].value_counts())