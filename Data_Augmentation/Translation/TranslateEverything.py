import pandas as pd
from pathlib import Path
from deep_translator import (
    GoogleTranslator,
    MicrosoftTranslator,
    DeeplTranslator,
    LibreTranslator,
    MyMemoryTranslator
)
import time

# ===== CONFIGURATION =====
# Choose your translator: "google", "microsoft", "deepl", "libre", "mymemory"
TRANSLATOR = "google"

# If using DeepL, set your API key here (free tier available at deepl.com)
DEEPL_API_KEY = None  # Replace with your key: "your-api-key-here"

# If using Microsoft, set your API key here
MICROSOFT_API_KEY = None  # Replace with your key

# If using LibreTranslator, set custom host (optional)
LIBRE_HOST = "https://libretranslate.com"  # Default public instance
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # Goes to SemEval/root 
INPUT_DIR = BASE_DIR / "artifacts/data/subtask1/train"
OUTPUT_DIR = BASE_DIR / "Data_Augmentation/Translation"

# Create output directory if it doesn't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

language_mapping = {
    #"amh": "Amharic",
    #"arb": "Arabic",
   # "ben": "Bengali",
    "deu": "German"
    #"eng": "English",
    #"fas": "Persian",
    #"hau": "Hausa",
    #"hin": "Hindi",
    #"ita": "Italian",
    #"khm": "Khmer",
    #"mya": "Burmese",
    #"nep": "Nepali",
    #"ori": "Odia",
    #"pan": "Punjabi",
    #"pol": "Polish",
    #"rus": "Russian",
   # "spa": "Spanish",
    #"swa": "Swahili",
   # "tel": "Telugu",
  #  "tur": "Turkish",
 #   "urd": "Urdu",
    #"zho": "Chinese"
}


def get_translator():
    """Get translator instance based on configuration."""
    if TRANSLATOR == "google":
        return GoogleTranslator(source='auto', target='en'), "google"
    elif TRANSLATOR == "microsoft":
        if not MICROSOFT_API_KEY:
            raise ValueError("MICROSOFT_API_KEY is required for Microsoft Translator")
        return MicrosoftTranslator(api_key=MICROSOFT_API_KEY, source='auto', target='en'), "microsoft"
    elif TRANSLATOR == "deepl":
        if not DEEPL_API_KEY:
            raise ValueError("DEEPL_API_KEY is required for DeepL Translator")
        return DeeplTranslator(api_key=DEEPL_API_KEY, source='auto', target='en'), "deepl"
    elif TRANSLATOR == "libre":
        return LibreTranslator(source='auto', target='en', base_url=LIBRE_HOST), "libre"
    elif TRANSLATOR == "mymemory":
        return MyMemoryTranslator(source='auto', target='en'), "mymemory"
    else:
        raise ValueError(f"Unknown translator: {TRANSLATOR}. Choose from: google, microsoft, deepl, libre, mymemory")


def translate_and_save():
    """Translate each language CSV and save individually."""
    
    translator, translator_name = get_translator()
    print(f"\nUsing translator: {translator_name.upper()}")
    
    for code, lang_name in language_mapping.items():
        input_file = INPUT_DIR / f"{code}.csv"
        
        # Check if file exists
        if not input_file.exists():
            print(f"[SKIP] File not found: {input_file}")
            continue
        
        print(f"\nProcessing {lang_name} ({code}.csv)...")
        
        try:
            df = pd.read_csv(input_file)
            print(f"  Loaded {len(df)} rows")
            
            # Skip translation if already English
            if code == "eng":
                print(f"  [SKIP] Already English")
                output_file = OUTPUT_DIR / f"{code}_translated_{translator_name}.csv"
                df.to_csv(output_file, index=False)
                print(f"  Saved to: {output_file}")
                continue
            
            # Translate text column
            translated_texts = []
            
            for idx, text in enumerate(df['text'], 1):
                try:
                    translated = translator.translate(str(text))
                    translated_texts.append(translated)
                    time.sleep(0.25)  # Wait 0.25 seconds between requests
                    if idx % 10 == 0:
                        print(f"  Translated {idx}/{len(df)} rows...")
                except Exception as e:
                    print(f"  [ERROR] Failed to translate row {idx}: {e}")
                    translated_texts.append(str(text))  # Keep original on error
            
            df['text_translated'] = translated_texts
            
            # Save translated CSV with translator name in filename
            output_file = OUTPUT_DIR / f"{code}_translated_{translator_name}.csv"
            df.to_csv(output_file, index=False)
            print(f"  ✓ Completed! Saved to: {output_file}")
            
        except Exception as e:
            print(f"  [ERROR] Failed to process {code}: {e}")
            continue
    
    print(f"\n{'='*60}")
    print(f"Translation complete! All files saved to: {OUTPUT_DIR}")
    print(f"{'='*60}")

if __name__ == "__main__":
    translate_and_save()