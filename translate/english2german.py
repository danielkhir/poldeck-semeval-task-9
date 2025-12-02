import pandas as pd
import torch
from transformers import MarianMTModel, MarianTokenizer
from tqdm import tqdm
import math

#this time with more configurability @tokenization but idk  if it's needed later, maybe it will come in handy for playing around 
# --- config --- 
INPUT_FILE = '../artifacts/data/subtask1/train/eng.csv'
OUTPUT_FILE = 'eng_translated_training_data_to_deu.csv'
MODEL_NAME = 'Helsinki-NLP/opus-mt-en-de'
BATCH_SIZE = 32  

def translate_csv(input_path, output_path):
    print(f"Loading data from {input_path}...")
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"Error: Could not find {input_path}")
        return

    if 'text' not in df.columns:
        print("Error: The CSV must contain a 'text' column.")
        print(f"Found columns: {df.columns.tolist()}")
        return

    print("Loading")    
    # Determine device 
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Running on device: {device}")

    tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    model = MarianMTModel.from_pretrained(MODEL_NAME).to(device)

    # Make sure text column is string type
    df['text'] = df['text'].astype(str)
    
    # Storage for translated texts
    translated_texts = []
    
    # --- BATCH PROCESSING ---
    num_batches = math.ceil(len(df) / BATCH_SIZE)
    
    print(f"Starting translation of {len(df)} rows... Depending on what device you're using, this may take a while.")
    
    for i in tqdm(range(0, len(df), BATCH_SIZE), total=num_batches, unit="batch"):     #is the progress bar necessary? no but i will not remove it no matter what
        # Get batch 
        batch_texts = df['text'][i : i + BATCH_SIZE].tolist()        
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)        
        with torch.no_grad():
            translated = model.generate(**inputs) # automatic unpacking of dict
        
        decoded = tokenizer.batch_decode(translated, skip_special_tokens=True)
        translated_texts.extend(decoded)

    # Add new column to dataframe for our translations 
    df['text_german'] = translated_texts

    # Save to new file  - name / path is defined at the Top!
    print(f"Saving translated data to {output_path}...")
    df.to_csv(output_path, index=False)
    print("Done!")

if __name__ == "__main__":
    translate_csv(INPUT_FILE, OUTPUT_FILE)