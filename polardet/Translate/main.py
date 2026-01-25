import torch
from transformers import MarianMTModel, MarianTokenizer, pipeline
from tqdm import tqdm
from pathlib import Path
from transformers import BitsAndBytesConfig

# Language mapping
LANGUAGE_MAPPING = {
    "amh": "Helsinki-NLP/opus-mt-mul-en",
    "arb": "Helsinki-NLP/opus-mt-ar-en",
    "ben": "Helsinki-NLP/opus-mt-bn-en",
    "deu": "Helsinki-NLP/opus-mt-de-en",
    "fas": "Helsinki-NLP/opus-mt-fa-en",
    "hau": "Helsinki-NLP/opus-mt-mul-en",
    "hin": "Helsinki-NLP/opus-mt-hi-en",
    "ita": "Helsinki-NLP/opus-mt-it-en",
    "khm": "Helsinki-NLP/opus-mt-mul-en",
    "mya": "Helsinki-NLP/opus-mt-mul-en",
    "nep": "Helsinki-NLP/opus-mt-mul-en",
    "ori": "Helsinki-NLP/opus-mt-mul-en",
    "pan": "Helsinki-NLP/opus-mt-mul-en",
    "pol": "Helsinki-NLP/opus-mt-pl-en",
    "rus": "Helsinki-NLP/opus-mt-ru-en",
    "spa": "Helsinki-NLP/opus-mt-es-en",
    "swa": "Helsinki-NLP/opus-mt-sw-en",
    "tel": "Helsinki-NLP/opus-mt-mul-en",
    "tur": "Helsinki-NLP/opus-mt-tr-en",
    "urd": "Helsinki-NLP/opus-mt-ur-en",
    "zho": "Helsinki-NLP/opus-mt-zh-en",
}

def translate_texts_using_machine_translation(texts: list[str], src_lang: str, device="cuda", batch_size=32) -> list[str]:
    """
    Translates a list of texts from source language to English.
    """
    if src_lang == "eng":
        return texts
        
    model_name = LANGUAGE_MAPPING.get(src_lang)
    if not model_name:
        print(f"Warning: No translation model found for {src_lang}. Skipping translation.")
        return texts

    print(f"Loading translation model {model_name} for {src_lang}...")
    try:
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name).to(device)
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        return texts

    translated_texts = []
    
    # Process in batches
    for i in tqdm(range(0, len(texts), batch_size), desc=f"Translating {src_lang}"):
        batch = texts[i : i + batch_size]
        try:
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                translated = model.generate(**inputs)
            
            decoded = [tokenizer.decode(t, skip_special_tokens=True) for t in translated]
            translated_texts.extend(decoded)
        except Exception as e:
            print(f"Error translating batch: {e}")
            translated_texts.extend(batch) # Fallback

    return translated_texts


def translate_texts_using_llm(texts: list[str], src_lang: str, device="cuda") -> list[str]:
    """
    Translates a list of texts from source language to English using TowerInstruct-7B-v0.2 LLM.
    """
    if src_lang == "eng":
        return texts
    
    #4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    language = {
        "eng": "English", "deu": "German", "spa": "Spanish", "fra": "French",
        "ita": "Italian", "por": "Portuguese", "nld": "Dutch", "kor": "Korean",
        "zho": "Chinese", "rus": "Russian"
    }

    source_language = language.get(src_lang, src_lang.title())
    
    print(f"Loading TowerInstruct-7B-v0.2 for {source_language} to English translation...")
    try:
        pipe = pipeline(
            "text-generation", 
            model="Unbabel/TowerInstruct-7B-v0.2", 
            model_kwargs={"quantization_config": bnb_config},
            device_map="auto"
        )
        pipe.tokenizer.padding_side = "left"
        if pipe.tokenizer.pad_token is None:
            pipe.tokenizer.pad_token = pipe.tokenizer.eos_token
    except Exception as e:
        print(f"Error loading TowerInstruct model: {e}")
        return texts
    
    translated_texts = []
    
    # Process one by one (faster for this model)
    for text in tqdm(texts, desc=f"Translating {src_lang} with LLM"):
        try:
            # Simpler prompt without chat template
            prompt = f"Translate from {source_language} to English:\n{source_language}: {text}\nEnglish:"
            
            output = pipe(prompt, max_new_tokens=128, do_sample=False, return_full_text=False)
            translation = output[0]["generated_text"].strip()
            
            translated_texts.append(translation)
            
        except Exception as e:
            print(f"Error translating text: {e}")
            translated_texts.append(text)  # Fallback to original
    
    return translated_texts


def main():
    print("Pain")
    import pandas as pd
    from pathlib import Path
    
    # Get the project root directory (3 levels up from this file)
    project_root = Path(__file__).resolve().parents[2]
    
    data_file = project_root / "artifacts/data/subtask1/train/deu.csv"
    output_file = project_root / "Data_Augmentation/Translation/quicktest_deu.csv"
    
    print(f"Reading from: {data_file}")
    data = pd.read_csv(data_file)
    output = translate_texts_using_llm(data["text"].tolist(), "deu")
    output_df = pd.DataFrame({"id": data["id"], "text": output})
    
    # Create output directory if it doesn't exist
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving to: {output_file}")
    output_df.to_csv(output_file, index=False)

    # Test with just 10 texts
    sample_texts = data["text"].tolist()[:10]
    output = translate_texts_using_llm(sample_texts, "deu")
    print(output)


if __name__ == "__main__":
    main()
