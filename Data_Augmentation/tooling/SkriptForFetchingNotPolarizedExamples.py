import pandas as pd 
import random
import time
import os
from datetime import datetime

from groq import Groq   #groq.com



"""
free tier
Meta Llama 4	meta-llama/llama-4-maverick-17b-128e-instruct	30 RPM  1k
meta-llama/llama-guard-4-12b   30 1k
OpenAI OSS	openai/gpt-oss-120b    30  		1k
OpenAI OSS	openai/gpt-oss-120b    30		1k
Qwen 3	qwen/qwen3-32b	60	
Kimi K2	moonshotai/kimi-k2-instruct          60      1k
"""



#ToDo 
# Extend Language SPecification - 
# Output name muss modell, und sprache spezifizieren. 
# system prompt muss sich ändern je nach sprache.


# Configuration Constants
TEMPERATURE = 0.7
MAX_TOKENS = 400
NUM_EXAMPLES = 4

MODEL_CONFIGS = {
    "qwen/qwen3-32b": {
        "rpm": 60,
        "description": "Qwen 3",
        "api_params": {
        "temperature":TEMPERATURE,
        "max_completion_tokens":MAX_TOKENS,
        "top_p":0.95,
        "reasoning_effort":"none",
        "stream":True,
        "stop":None
        }
    },
    "moonshotai/kimi-k2-instruct": {
        "rpm": 60,
        "description": "Kimi K2",
        "api_params": {
        "temperature":TEMPERATURE,
        "max_completion_tokens":MAX_TOKENS,
        "top_p":1,       
        "stream":True,
        "stop":None
        }
    },
    "meta-llama/llama-4-maverick-17b-128e-instruct": {
        "rpm": 30,
        "description": "Meta Llama 4",
        "api_params": {
        "temperature":TEMPERATURE,
        "max_completion_tokens":MAX_TOKENS,
        "top_p":1,       
        "stream":True,
        "stop":None
        }
    },    
    "meta-llama/llama-guard-4-12b": { #this is a safety filter model it cannot be used to geneate polarized data. i want to test if this would throw an issue for any of the prompts 
        "rpm": 30,
        "description": "Llama Guard 4",
        "api_params": {
        "temperature":TEMPERATURE,
        "max_completion_tokens":MAX_TOKENS,
        "top_p":1,       
        "stream":True,
        "stop":None
        }
    },
    "openai/gpt-oss-120b": {
        "rpm": 30,
        "description": "OpenAI OSS",
        "api_params": {
        "temperature":TEMPERATURE,
        "max_completion_tokens":MAX_TOKENS,
        "top_p":1,       
        "stream":True,
        "reasoning_effort":"none",
        "stop":None
        }
    }
}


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


#MUST CONFIGURE
LANGUAGE = "eng"   #eng, deu for now        ## pick the langauge from the dictionary above!
language_prompt = language_mapping[LANGUAGE]
#MODEL_NAME = "moonshotai/kimi-k2-instruct"
#MODEL_NAME = "meta-llama/llama-4-maverick-17b-128e-instruct"
#MODEL_NAME = "openai/gpt-oss-120b"
#MODEL_NAME = "meta-llama/llama-guard-4-12b"
MODEL_NAME = "qwen/qwen3-32b"

#Optional
TOTAL_CALLS = 500
SECONDS_PER_BATCH = 60
CALLS_PER_MINUTE = MODEL_CONFIGS[MODEL_NAME]["rpm"]

INPUT_FILE = f"../artifacts/data/subtask1/train/{LANGUAGE}.csv"     # your base data / initial polarized data needs to be named like this + in the semeval format
MODEL_NAME_SAFE = MODEL_NAME.replace("/", "_")
OUTPUT_FILE = f"output_{LANGUAGE}_{MODEL_NAME_SAFE}_nonpolarized.csv"
CHECKPOINT_FILE = f"checkpoint_{LANGUAGE}_{MODEL_NAME_SAFE}_nonpolarized.csv"

random.seed(42)


def load_polarized_data(filepath):
    """Load and filter polarized data from CSV."""
    data = pd.read_csv(filepath)
    data.query('polarization == 0', inplace=True)
    return data

# some models tended to overfit to the prompt  ( when the prompt explained what to do in detail) examples or simply kept a very specific tone.  
def create_system_instruction(examples):
    """Create system instruction prompt with examples."""
    formatted_examples = "\n".join([f"- {ex}" for ex in examples])
    return (
        """
        You are a helpful Data Creator. You will be provided with multiple examples of \
        data instances. They are all non-polarized comments. Create a new non-polarized comment based on the examples \
        and only Output your created example, nothing more
        The Prompt examples are provided in {language_name}. Your answer must also be in {language_name}.
        """
        "\n\n### Examples:\n"
        f"{formatted_examples}"
    )


def generate_single_comment(client, data):
    """Generate a single polarized comment using the API."""
    prompt_examples = data['text'].sample(n=NUM_EXAMPLES).tolist()
    system_instruction = create_system_instruction(prompt_examples)
    
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": system_instruction
            },
        ],
        **MODEL_CONFIGS[MODEL_NAME]["api_params"]
    )
    
    full_response = ""
    for chunk in completion:
        content = chunk.choices[0].delta.content or ""
        if content:
            print(content, end='')
            full_response += content
    
    return full_response.strip()      # i am not sure if i should leave the strip here  i think the training and validation data is striped as well so i guess going for strip is sensible : Is our input striped again? 


def save_checkpoint(generated_data, filename=CHECKPOINT_FILE):
    """Save current progress to checkpoint file."""
    df = pd.DataFrame(generated_data, columns=['text'])
    df.to_csv(filename, index=False)


def main():
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY environment variable not set")
    
    
    print(f"Loading data from {INPUT_FILE}...")
    data = load_polarized_data(INPUT_FILE)
    print(f"Loaded {len(data)} polarized comments")
    
    client = Groq()
    generated_data = []
    num_batches = (TOTAL_CALLS + CALLS_PER_MINUTE - 1) // CALLS_PER_MINUTE
    total_calls_made = 0
    
    print(f"\nStarting generation: {TOTAL_CALLS} calls across {num_batches} batches")
    print(f"Rate limit: {CALLS_PER_MINUTE} calls per minute\n")
    
    # Generate data in batches
    for batch_idx in range(num_batches):
        calls_in_batch = min(CALLS_PER_MINUTE, TOTAL_CALLS - total_calls_made)
        print(f"\n{'='*60}")
        print(f"Batch {batch_idx + 1}/{num_batches} - Generating {calls_in_batch} comments")
        print(f"{'='*60}\n")
        
        for call_idx in range(calls_in_batch):
            try:
                response = generate_single_comment(client, data)
                generated_data.append(response)
                total_calls_made += 1
                print(f"\n[✓] Call {total_calls_made}/{TOTAL_CALLS} completed\n")
                
            except Exception as e:
                print(f"\n[✗] Error during API call {total_calls_made + 1}: {e}")
                generated_data.append("")  # Empty entry for failed calls
                total_calls_made += 1
        
        # Save checkpoint after each batch
        save_checkpoint(generated_data)
        print(f"\n[Checkpoint saved: {len(generated_data)} entries]")
        
        # Sleep between batches (except after the last batch)
        if batch_idx < num_batches - 1:
            print(f"Waiting {SECONDS_PER_BATCH} seconds before next batch...")
            time.sleep(SECONDS_PER_BATCH)
    
    # Save final results
    df_results = pd.DataFrame(generated_data, columns=['text'])
    df_results = df_results[df_results['text'] != ""]  # Filter out empty entries
    df_results.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\n{'='*60}")
    print(f"Generation complete!")
    print(f"Total calls made: {total_calls_made}")
    print(f"Successful generations: {len(df_results)}")
    print(f"Failed generations: {total_calls_made - len(df_results)}")
    print(f"Output saved to: {OUTPUT_FILE}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
