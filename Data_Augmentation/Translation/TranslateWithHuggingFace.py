import pandas as pd
from pathlib import Path
from transformers import MarianMTModel, MarianTokenizer
import torch

# ===== CONFIGURATION =====
BATCH_SIZE = 32  # Number of texts to translate at once
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # Goes to SemEval/root 
INPUT_DIR = BASE_DIR / "artifacts/data/subtask1/train"
OUTPUT_DIR = BASE_DIR / "Data_Augmentation/Translation"

# Create output directory if it doesn't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Language mapping with corresponding MarianMT model names
language_mapping = {
    "amh": {"name": "Amharic", "model": "Helsinki-NLP/opus-mt-mul-en"},  # Multilingual
    "arb": {"name": "Arabic", "model": "Helsinki-NLP/opus-mt-ar-en"},
    "ben": {"name": "Bengali", "model": "Helsinki-NLP/opus-mt-bn-en"},
    "deu": {"name": "German", "model": "Helsinki-NLP/opus-mt-de-en"},
    # "eng": {"name": "English", "model": None},  # Skip English
    "fas": {"name": "Persian", "model": "Helsinki-NLP/opus-mt-fa-en"},
    "hau": {"name": "Hausa", "model": "Helsinki-NLP/opus-mt-mul-en"},  # Multilingual
    "hin": {"name": "Hindi", "model": "Helsinki-NLP/opus-mt-hi-en"},
    "ita": {"name": "Italian", "model": "Helsinki-NLP/opus-mt-it-en"},
    "khm": {"name": "Khmer", "model": "Helsinki-NLP/opus-mt-mul-en"},  # Multilingual
    "mya": {"name": "Burmese", "model": "Helsinki-NLP/opus-mt-mul-en"},  # Multilingual
    "nep": {"name": "Nepali", "model": "Helsinki-NLP/opus-mt-mul-en"},  # Multilingual
    "ori": {"name": "Odia", "model": "Helsinki-NLP/opus-mt-mul-en"},  # Multilingual
    "pan": {"name": "Punjabi", "model": "Helsinki-NLP/opus-mt-mul-en"},  # Multilingual
    "pol": {"name": "Polish", "model": "Helsinki-NLP/opus-mt-pl-en"},
    "rus": {"name": "Russian", "model": "Helsinki-NLP/opus-mt-ru-en"},
    "spa": {"name": "Spanish", "model": "Helsinki-NLP/opus-mt-es-en"},
    "swa": {"name": "Swahili", "model": "Helsinki-NLP/opus-mt-sw-en"},
    "tel": {"name": "Telugu", "model": "Helsinki-NLP/opus-mt-mul-en"},  # Multilingual
    "tur": {"name": "Turkish", "model": "Helsinki-NLP/opus-mt-tr-en"},
    "urd": {"name": "Urdu", "model": "Helsinki-NLP/opus-mt-ur-en"},
    "zho": {"name": "Chinese", "model": "Helsinki-NLP/opus-mt-zh-en"},
}


def translate_batch(texts, model, tokenizer):
    """Translate a batch of texts using MarianMT."""
    try:
        # Tokenize and move to device
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        
        # Generate translations
        translated = model.generate(**inputs)
        
        # Decode translations
        return [tokenizer.decode(t, skip_special_tokens=True) for t in translated]
    except Exception as e:
        print(f"    [ERROR] Batch translation failed: {e}")
        # Return original texts on error
        return texts


def translate_language(code, lang_info):
    """Translate a single language file."""
    input_file = INPUT_DIR / f"{code}.csv"
    
    # Check if input file exists
    if not input_file.exists():
        print(f"[SKIP] File not found: {input_file}")
        return
    
    lang_name = lang_info["name"]
    model_name = lang_info["model"]
    
    print(f"\n{'#'*70}")
    print(f"# Processing: {lang_name} ({code})")
    print(f"# Model: {model_name}")
    print(f"{'#'*70}")
    
    try:
        # Load data
        df = pd.read_csv(input_file)
        print(f"  Loaded {len(df)} rows")
        
        # Load model and tokenizer
        print(f"  Loading model...")
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name).to(DEVICE)
        model.eval()  # Set to evaluation mode
        print(f"  Model loaded on {DEVICE}")
        
        # Translate in batches
        texts_list = df['text'].tolist()
        translated_texts = []
        total_rows = len(texts_list)
        
        for batch_start in range(0, total_rows, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, total_rows)
            batch = texts_list[batch_start:batch_end]
            
            print(f"  Translating batch {batch_start + 1}-{batch_end}/{total_rows}...")
            
            # Translate batch
            translated_batch = translate_batch(batch, model, tokenizer)
            translated_texts.extend(translated_batch)
        
        # Add translated column
        df['text_translated'] = translated_texts
        
        # Save output
        output_file = OUTPUT_DIR / f"{code}_translated_huggingface.csv"
        df.to_csv(output_file, index=False)
        
        print(f"  ✓ Completed! Saved to: {output_file}")
        print(f"  Total translated: {len(translated_texts)}/{total_rows}")
        
        # Clean up model from memory
        del model
        del tokenizer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
    except Exception as e:
        print(f"  [ERROR] Failed to process {lang_name}: {e}")
        return


def main():
    print(f"\n{'*'*70}")
    print(f"* HuggingFace MarianMT Translation")
    print(f"* Device: {DEVICE}")
    print(f"* Batch Size: {BATCH_SIZE}")
    print(f"* Total languages: {len(language_mapping)}")
    print(f"{'*'*70}\n")
    
    for code, lang_info in language_mapping.items():
        try:
            translate_language(code, lang_info)
        except Exception as e:
            print(f"\n[ERROR] Failed to process {code}: {e}")
            continue
    
    print(f"\n{'*'*70}")
    print(f"* ALL LANGUAGES PROCESSED!")
    print(f"* Results saved to: {OUTPUT_DIR}")
    print(f"{'*'*70}")


if __name__ == "__main__":
    main()
