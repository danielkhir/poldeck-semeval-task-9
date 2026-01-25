# Google Colab version - Run this in a Colab notebook cell

import pandas as pd 
from pathlib import Path

# ===== OPTION 1: Using Google Drive =====
# Uncomment these lines if you want to use Google Drive:
# from google.colab import drive
# drive.mount('/content/drive')
# BASE_PATH = "/content/drive/MyDrive/SemEval"  # Adjust to your Drive folder

# ===== OPTION 2: Upload files directly to Colab =====
# If you upload files to Colab's /content/ directory, use:
BASE_PATH = "/content/SemEval"

# Create paths
artifacts_path = Path(BASE_PATH) / "artifacts/data/subtask1/train"
augmentation_path = Path(BASE_PATH) / "Data_Augmentation"

# Load base data
print("Loading base data...")
data_base = pd.read_csv(artifacts_path / "eng.csv")

# Load augmented data
print("Loading augmented data...")
data_polarized = pd.read_csv(augmentation_path / "output_eng_moonshotai_kimi-k2-instruct.csv")
data_not_polarized = pd.read_csv(augmentation_path / "output_eng_moonshotai_kimi-k2-instruct_nonpolarized.csv")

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
print("Combining datasets...")
combined_data = pd.concat([data_base, data_polarized, data_not_polarized], ignore_index=True)

# Save to CSV
output_file = artifacts_path / "eng_augmented_pol_and_notpolarized.csv"
output_file.parent.mkdir(parents=True, exist_ok=True)
combined_data.to_csv(output_file, index=False)

print(f"\n{'='*60}")
print(f"✓ Combined data saved to: {output_file}")
print(f"{'='*60}")
print(f"Total rows: {len(combined_data):,}")
print(f"  - Base data: {len(data_base):,}")
print(f"  - Augmented polarized: {len(data_polarized):,}")
print(f"  - Augmented non-polarized: {len(data_not_polarized):,}")
print(f"\nPolarization distribution:")
print(combined_data['polarization'].value_counts())
print(f"{'='*60}")
