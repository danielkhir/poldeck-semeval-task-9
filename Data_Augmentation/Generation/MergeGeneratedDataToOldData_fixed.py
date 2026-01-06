"""
Merges generated data (polarized + non-polarized) from multiple models 
with the original training data for each language.
"""
import pandas as pd
import uuid
from pathlib import Path

# Setup paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent  # SemEval/
INPUT_DIR = BASE_DIR / "artifacts/data/subtask1/train"
GENERATED_DIR = Path(__file__).resolve().parent / "Generated_Data"
OUTPUT_DIR = Path(__file__).resolve().parent / "Generated_Data_Merged"

# Create output directory if it doesn't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

language_mapping = {
    "amh": "Amharic",
    "arb": "Arabic",
    "ben": "Bengali",
    "deu": "German",
    "eng": "English",
    "fas": "Persian",
    "hau": "Hausa",
    "hin": "Hindi",
    "ita": "Italian",
    "khm": "Khmer",
    "mya": "Burmese",
    "nep": "Nepali",
    "ori": "Odia",
    "pan": "Punjabi",
    "pol": "Polish",
    "rus": "Russian",
    "spa": "Spanish",
    "swa": "Swahili",
    "tel": "Telugu",
    "tur": "Turkish",
    "urd": "Urdu",
    "zho": "Chinese"
}

# Models to merge
MODELS = [
    "qwen/qwen3-32b",
    "moonshotai/kimi-k2-instruct",
    "openai/gpt-oss-120b"
]

# Convert model names to safe versions (replace "/" with "_")
MODELS_SAFE = [model.replace("/", "_") for model in MODELS]


def merge_language_data(language_code, language_name):
    """Merge generated data from all models for a single language."""
    
    # Load base training data
    base_file = INPUT_DIR / f"{language_code}.csv"
    if not base_file.exists():
        print(f"[SKIP] Base file not found: {base_file}")
        return
    
    base_data = pd.read_csv(base_file)
    print(f"\nProcessing {language_name} ({language_code})...")
    print(f"  Base data: {len(base_data)} rows")
    
    merged_data = base_data.copy()
    total_generated = 0
    
    # Process each model
    for model_name_safe in MODELS_SAFE:
        # Polarized data
        polarized_file = GENERATED_DIR / f"output_{language_code}_{model_name_safe}.csv"
        if polarized_file.exists():
            try:
                data_polarized = pd.read_csv(polarized_file)
                data_polarized["polarization"] = 1
                data_polarized["id"] = [f"gen_{model_name_safe}_{uuid.uuid4()}" for _ in range(len(data_polarized))]
                data_polarized["model_used"] = model_name_safe
                merged_data = pd.concat([merged_data, data_polarized], ignore_index=True)
                print(f"  + {model_name_safe} (polarized): {len(data_polarized)} rows")
                total_generated += len(data_polarized)
            except Exception as e:
                print(f"  [ERROR] Failed to load {polarized_file}: {e}")
        
        # Non-polarized data
        nonpolarized_file = GENERATED_DIR / f"output_{language_code}_{model_name_safe}_nonpolarized.csv"
        if nonpolarized_file.exists():
            try:
                data_nonpolarized = pd.read_csv(nonpolarized_file)
                data_nonpolarized["polarization"] = 0
                data_nonpolarized["id"] = [f"gen_{model_name_safe}_{uuid.uuid4()}" for _ in range(len(data_nonpolarized))]
                data_nonpolarized["model_used"] = model_name_safe
                merged_data = pd.concat([merged_data, data_nonpolarized], ignore_index=True)
                print(f"  + {model_name_safe} (non-polarized): {len(data_nonpolarized)} rows")
                total_generated += len(data_nonpolarized)
            except Exception as e:
                print(f"  [ERROR] Failed to load {nonpolarized_file}: {e}")
    
    # Save merged data
    output_file = OUTPUT_DIR / f"merged_{language_code}_all_models.csv"
    merged_data.to_csv(output_file, index=False)
    
    print(f"  ✓ Merged: {len(merged_data)} total rows ({total_generated} generated)")
    print(f"  Saved to: {output_file}")


def main():
    print(f"\n{'*'*70}")
    print(f"* Merging Generated Data with Original Training Data")
    print(f"* Models: {', '.join(MODELS_SAFE)}")
    print(f"* Languages: {len(language_mapping)}")
    print(f"{'*'*70}")
    
    for language_code, language_name in language_mapping.items():
        try:
            merge_language_data(language_code, language_name)
        except Exception as e:
            print(f"\n[ERROR] Failed to process {language_name}: {e}")
            continue
    
    print(f"\n{'*'*70}")
    print(f"* MERGE COMPLETE!")
    print(f"* All files saved to: {OUTPUT_DIR}")
    print(f"{'*'*70}")


if __name__ == "__main__":
    main()
