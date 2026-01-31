import torch
from transformers import MarianMTModel, MarianTokenizer, pipeline
from tqdm import tqdm
from pathlib import Path
from transformers import BitsAndBytesConfig
import pandas as pd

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


def translate_texts_using_machine_translation(
    Untranslated_Text: pd.DataFrame, src_lang: str, device="cuda", batch_size=32
) -> pd.DataFrame:
    """
    Translates a list of texts from source language to English.
    """
    if src_lang == "eng":
        return Untranslated_Text

    model_name = LANGUAGE_MAPPING.get(src_lang)
    if not model_name:
        print(
            f"Warning: No translation model found for {src_lang}. Skipping translation."
        )
        return Untranslated_Text

    print(f"Loading translation model {model_name} for {src_lang}...")
    try:
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name).to(device)
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        raise RuntimeError(
            f"Failed to load translation model {model_name} for {src_lang}"
        ) from e

    translated_texts = []

    # Process in batches
    for i in tqdm(
        range(0, len(Untranslated_Text), batch_size), desc=f"Translating {src_lang}"
    ):
        batch = Untranslated_Text["text"][i : i + batch_size]
        try:
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                translated = model.generate(**inputs)

            decoded = [
                tokenizer.decode(t, skip_special_tokens=True) for t in translated
            ]
            translated_texts.extend(decoded)
        except Exception as e:
            print(f"Error translating batch: {e}")
            raise RuntimeError(
                f"Failed to translate batch {i // batch_size + 1} for {src_lang}"
            ) from e

    Untranslated_Text["text"] = translated_texts
    return Untranslated_Text


def translate_texts_using_llm(
    Untranslated_Text: pd.DataFrame,
    src_lang: str,
    device="cuda",
    model_name="qwen",
    artifact_dir=None,
) -> pd.DataFrame:
    """
    Translates a list of texts from source language to English using LLM.

    Args:
        model_name: "tower" for TowerInstruct-7B-v0.2, "llama" for Llama 3.1-8B, or "qwen" for Qwen2.5-14B-Instruct
    """
    if src_lang == "eng":
        return Untranslated_Text

    existing_translations = check_existence_of_translations(
        artifact_dir, model_name, src_lang
    )
    if existing_translations is not None:
        print(f"Using cached translations with {len(existing_translations)} rows")
        return existing_translations

    # 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    language = {
        "eng": "English",
        "deu": "German",
        "spa": "Spanish",
        "fra": "French",
        "por": "Portuguese",
        "nld": "Dutch",
        "kor": "Korean",
        "zho": "Chinese",
        "rus": "Russian",
    }

    source_language = language.get(src_lang, src_lang.title())

    # Model selection
    if model_name == "tower":
        model_id = "Unbabel/TowerInstruct-7B-v0.2"
        print(
            f"Loading TowerInstruct-7B-v0.2 for {source_language} to English translation..."
        )  # hallucinates wildly
    elif model_name == "llama":
        model_id = "meta-llama/Llama-3.1-8B-Instruct"  # you need approval on huggingface to run this model should have checked before...
        print(f"Loading Llama 3.1-8B for {source_language} to English translation...")
    elif model_name == "qwen":
        model_id = "Qwen/Qwen2.5-14B-Instruct"
        print(
            f"Loading Qwen2.5-14B-Instruct for {source_language} to English translation..."
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    try:
        pipe = pipeline(
            "text-generation",
            model=model_id,
            model_kwargs={"quantization_config": bnb_config},
            device_map="auto",
        )
        pipe.tokenizer.padding_side = "left"
        if pipe.tokenizer.pad_token is None:
            pipe.tokenizer.pad_token = pipe.tokenizer.eos_token
    except Exception as e:
        print(f"Error loading {model_id}: {e}")
        raise RuntimeError(f"Failed to load LLM model {model_id} for {src_lang}") from e

    translated_texts = []

    # Process one by one
    for text in tqdm(
        Untranslated_Text["text"], desc=f"Translating {src_lang} with {model_name}"
    ):
        try:
            # Different prompts for different models
            if model_name == "tower":
                prompt = f"Translate this {source_language} text to English: {text}"
            elif model_name == "llama":
                prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nTranslate the following {source_language} text to English. Only provide the translation, nothing else:\n\n{text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            elif model_name == "qwen":
                prompt = f"<|im_start|>user\nTranslate the following {source_language} text to English. Only provide the translation, nothing else. Do not comment or explain anything, only output the exact translation:\n\n{text}<|im_end|>\n<|im_start|>assistant\n"

            output = pipe(
                prompt, max_new_tokens=128, do_sample=False, return_full_text=False
            )
            raw_translation = output[0]["generated_text"]

            # Extract clean translation
            translation = extract_translation(raw_translation, model_name, text)

            print(f"Raw: {raw_translation}")
            print(f"Clean: {translation}")

            translated_texts.append(translation)

        except Exception as e:
            print(f"Error translating text: {e}")
            translated_texts.append(text)  # Fallback to original

    Untranslated_Text["text"] = translated_texts
    save_path = (
        artifact_dir.parent
        / f"{artifact_dir.stem}_{src_lang}_translated_to_eng_{model_name}.csv"
    )
    Untranslated_Text.to_csv(save_path, index=False)
    return Untranslated_Text


def extract_translation(raw_translation: str, model_name: str, text: str) -> str:
    """
    Extracts clean translation from raw LLM output.
    """
    translation = raw_translation.strip()

    if model_name == "llama":
        # Clean up Llama output
        translation = translation.replace("<|eot_id|>", "").strip()
    elif model_name == "qwen":
        # Clean up Qwen output
        translation = translation.replace("<|im_end|>", "").strip()

    # Common cleanup for all models
    prefixes_to_remove = [
        "Here is my translation:",
        "Here's my translation:",
        "The translation is:",
        "Translation:",
        "English:",
        "In English:",
        "The English translation is:",
    ]

    for prefix in prefixes_to_remove:
        if translation.lower().startswith(prefix.lower()):
            translation = translation[len(prefix) :].strip()
            break

    # Remove quotes if wrapped
    if translation.startswith('"') and translation.endswith('"'):
        translation = translation[1:-1].strip()
    if translation.startswith("'") and translation.endswith("'"):
        translation = translation[1:-1].strip()

    return translation


def check_existence_of_translations(artifact_dir, model_name, src_lang="deu"):
    """Checks if translations already exist to avoid redundant calls. / We dont want to run llm inference if not necessary :skull:"""
    if artifact_dir:
        # Use same path pattern as in translate_texts_using_llm
        save_path = (
            artifact_dir.parent
            / f"{artifact_dir.stem}_{src_lang}_translated_to_eng_{model_name}.csv"
        )
        if save_path.exists():
            print(
                f"Translations already exist at {save_path}. Loading existing translations."
            )
            return pd.read_csv(save_path)
        else:
            return None
    else:
        raise ValueError("No artifact directory path provided")


def main():
    print("Pain")

    project_root = Path(__file__).resolve().parents[2]
    # data_file = project_root / "artifacts/data/subtask1/train/deu.csv"
    data_file = project_root / "artifacts/data/subtask1/train/deu_part_1.csv"
    print(f"Reading from: {data_file}")
    data = pd.read_csv(data_file)
    # sample_texts = data["text"].tolist()[:3]  # Test with just 3 texts
    # print(sample_texts)

    # Test with Qwen 2.5-14B
    # output = translate_texts_using_llm(sample_texts, "deu", model_name="qwen")
    model_name = "qwen"
    translated_data = translate_texts_using_llm(
        data, "deu", model_name=model_name, artifact_dir=data_file
    )
    if translated_data is None:
        print("Translation failed or was skipped.")
        return

    folder = Path(project_root / "artifacts/data/")
    folder.mkdir(parents=True, exist_ok=True)
    save_dir = project_root / "artifacts/data/subtask1/train_augmented/"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_file = save_dir / f"deu_translated_to_eng_{model_name}.csv"
    translated_data.to_csv(save_file, index=False)
    print(
        f"Saved {len(translated_data)} translations to {save_file.name}, originally there were {len(data)} rows."
    )


if __name__ == "__main__":
    main()


# todo
# implement caching of translations to avoid redundant calls
# when should i actually call the translation functions ?
# implement a check if the input data has the same length as the cached data // compare for idendity
# where should this happen ? probably in one of these files?
# implement naming convention, implement config options to select model etc.
# naming conventiom deu_translated_to_eng_{model_name}
# save to /artifacts/data/{task}/train_augmented/{naming_convention}.csv
# deu0


# Generate augmented data ->
#   Just for english.   One With a lot of 0 train data. One with a lot of 1 train data. One with 0 and 1 generated
#   Just for german. One With a lot of 0 train data. One with a lot of 1 train data. One with 0 and 1 generated
#   For English and german. One with a lot of 0 train data. one with a lot of 1 train data. One with 0 and 1 generated
#
#
#
