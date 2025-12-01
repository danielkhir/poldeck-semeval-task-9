# create requirements file later

import pandas as pd
from transformers import pipeline

# Load dataset - I guess ill have to make it more relative later, if it's suppsed to run when called from a file
filename = '../artifacts/data/subtask1/train/deu.csv'
df = pd.read_csv(filename)

# Achtung Download incoming 298MB model size
print("-----Loading model...-----")
translator = pipeline("translation", model="Helsinki-NLP/opus-mt-de-en")  

print("Starting translation...")


texts = df['text'].tolist()  # for batch processing
translated_texts = []

# havent payed around with batch_size yet
batch_size = 32
for i in range(0, len(texts), batch_size):
    batch = texts[i:i+batch_size]
    # model returns a list of dicts: [{'translation_text': ''englischer text''}] oder so
    results = translator(batch)
    translations = [res['translation_text'] for res in results]
    #['This is the first sentence.', 'This is the second sentence.']
    translated_texts.extend(translations)
    
    # Print progress
    if i % 100 == 0:
        print(f"Processed {i}/{len(texts)} rows")

# Assign back to dataframe
df['text_en'] = translated_texts

# Save the augmented dataset
output_filename = 'deu_translated_local.csv'
df.to_csv(output_filename, index=False)

print(f"Done! Saved to {output_filename}")