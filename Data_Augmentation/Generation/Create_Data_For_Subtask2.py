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
        "reasoning_effort":"low",
        "stop":None
        }
    }
}


language_mapping = {

    "deu": "German",
    "eng": "English",

}



#MUST CONFIGURE
#MODEL_NAME = "moonshotai/kimi-k2-instruct"
#MODEL_NAME = "meta-llama/llama-4-maverick-17b-128e-instruct"
#MODEL_NAME = "openai/gpt-oss-120b"
#MODEL_NAME = "meta-llama/llama-guard-4-12b"  # this one wont work! its a safety model i just wanted to see what it does when i feed it with my prompt :) 
MODEL_NAME = "qwen/qwen3-32b"

#Optional
TOTAL_CALLS = 2000
SECONDS_PER_BATCH = 10
CALLS_PER_MINUTE = MODEL_CONFIGS[MODEL_NAME]["rpm"]

random.seed(42)


def load_polarized_data(filepath):
    """Load and filter polarized data from CSV."""
    data = pd.read_csv(filepath)
    
    # only load polarized examples
    polarization_columns = ['political', 'racial/ethnic', 'religious', 'gender/sexual', 'other']
    polarized_mask = data[polarization_columns].eq(1).any(axis=1)
    
    return data[polarized_mask]

# some models tended to overfit to the prompt  ( when the prompt explained what to do in detail) examples or simply kept a very specific tone.  
def create_system_instruction(examples, language_name, contained_labels: str):
    """Create system instruction prompt with examples."""
    formatted_examples = "\n".join([f"- {ex}" for ex in examples])
    return (
        f"""
        You are a helpful Data Creator. You will be provided with multiple examples of \
        data instances. You will be provided with social media messages that can be categorized into the following categories of polarization: {contained_labels}. Your task is to generate new 
        social media messages based on the examples i will provide to you know. DO NOT OUTPUT ANYTHING OTHER THAN THESE COMMENTS I AM PROMPTING YOU TO GENERATE! Remember they all have the following polarization properties: {contained_labels}.
        Create a new comment based on the examples and the very same polarization properties.         "\n\n### Examples:\n"
        f"{formatted_examples}"""
    )
        
        

def generate_single_comment(client, data, language_name):
    """Generate a single polarized comment using the API."""
    
    # First, sample one random row
    initial_row = data.sample(n=1).iloc[0]
    
    # Find which polarization categories this row belongs to
    polarization_columns = ['political', 'racial/ethnic', 'religious', 'gender/sexual', 'other']
    active_categories = [col for col in polarization_columns if initial_row[col] == 1]
    if active_categories:
        category_mask = data[active_categories].eq(1).any(axis=1)
        filtered_data = data[category_mask]
        
        # Sample remaining examples from filtered data
        remaining_samples = min(NUM_EXAMPLES - 1, len(filtered_data) - 1)
        if remaining_samples > 0:
            additional_examples = filtered_data.sample(n=remaining_samples)['text'].tolist()
        else:
            additional_examples = []
    else:
        return None, None
    
    # Combine initial example with additional examples
    prompt_examples = [initial_row['text']] + additional_examples
    
    # Create contained_labels string from active categories
    contained_labels = ", ".join(active_categories) if active_categories else "general"
    
    system_instruction = create_system_instruction(prompt_examples, language_name, contained_labels)
    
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
    
    # Create label vector in the specified order
    label_vector = [1 if col in active_categories else 0 for col in polarization_columns]
    
    return full_response.strip(), label_vector      # i am not sure if i should leave the strip here  i think the training and validation data is striped as well so i guess going for strip is sensible : Is our input striped again? 


def save_checkpoint(generated_data, filename):
    """Save current progress to checkpoint file."""
    if generated_data:
        # Extract texts and labels
        texts = [item['text'] for item in generated_data]
        df = pd.DataFrame({'text': texts})
        
        # Add label columns
        polarization_columns = ['political', 'racial/ethnic', 'religious', 'gender/sexual', 'other']
        for i, col in enumerate(polarization_columns):
            df[col] = [item['labels'][i] if item['labels'] else 0 for item in generated_data]
    else:
        # Create empty DataFrame with proper columns
        columns = ['text'] + ['political', 'racial/ethnic', 'religious', 'gender/sexual', 'other']
        df = pd.DataFrame(columns=columns)
    
    df.to_csv(filename, index=False)


def process_language(language_code, language_name, client):
    """Process data generation for a single language."""
    input_file = f"../../artifacts/data/subtask2/train/{language_code}.csv"
    model_name_safe = MODEL_NAME.replace("/", "_")
    output_file = f"../Generation/Generated_Data/output_{language_code}_{model_name_safe}_subtask2_polarized.csv"
    checkpoint_file = f"../Generation/Generated_Data/checkpoint_{language_code}_{model_name_safe}_subtask2_polarized.csv"
    
    # Check if input file exists
    if not os.path.exists(input_file):
        print(f"\n[SKIP] Input file not found for {language_name} ({language_code}): {input_file}")
        return
    
    print(f"\n{'#'*70}")
    print(f"# Processing Language: {language_name} ({language_code})")
    print(f"{'#'*70}")
    
    print(f"Loading data from {input_file}...")
    data = load_polarized_data(input_file)
    print(f"Loaded {len(data)} polarized comments")
    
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
                response, labels = generate_single_comment(client, data, language_name)
                if response is not None:
                    generated_data.append({
                        'text': response,
                        'labels': labels
                    })
                    total_calls_made += 1
                    print(f"\n[✓] Call {total_calls_made}/{TOTAL_CALLS} completed\n")
                else:
                    print("Not enough polarized examples for this combination, skipping...") 
            except Exception as e:
                print(f"\n[✗] Error during API call {total_calls_made + 1}: {e}")
                generated_data.append({
                    'text': "",
                    'labels': [0, 0, 0, 0, 0]  # Default empty labels for failed calls
                })
                total_calls_made += 1
        
        # Save checkpoint after each batch
        save_checkpoint(generated_data, checkpoint_file)
        print(f"\n[Checkpoint saved: {len(generated_data)} entries]")
        
        # Sleep between batches (except after the last batch)
        if batch_idx < num_batches - 1:
            print(f"Waiting {SECONDS_PER_BATCH} seconds before next batch...")
            time.sleep(SECONDS_PER_BATCH)
    
    # Save final results
    if generated_data:
        # Extract texts and labels
        texts = [item['text'] for item in generated_data]
        df_results = pd.DataFrame({'text': texts})
        
        # Add label columns
        polarization_columns = ['political', 'racial/ethnic', 'religious', 'gender/sexual', 'other']
        for i, col in enumerate(polarization_columns):
            df_results[col] = [item['labels'][i] if item['labels'] else 0 for item in generated_data]
        
        # Filter out empty and None entries
        df_results = df_results[(df_results['text'] != "") & (df_results['text'].notna())]
    else:
        # Create empty DataFrame with proper columns
        columns = ['text'] + ['political', 'racial/ethnic', 'religious', 'gender/sexual', 'other']
        df_results = pd.DataFrame(columns=columns)
    
    df_results.to_csv(output_file, index=False)
    
    print(f"\n{'='*60}")
    print(f"Generation complete for {language_name}!")
    print(f"Total calls made: {total_calls_made}")
    print(f"Successful generations: {len(df_results)}")
    print(f"Failed generations: {total_calls_made - len(df_results)}")
    print(f"Output saved to: {output_file}")
    print(f"{'='*60}")


def main():
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY environment variable not set")
    
    client = Groq()
    
    print(f"\n{'*'*70}")
    print(f"* Starting data generation for ALL languages")
    print(f"* Model: {MODEL_NAME}")
    print(f"* Total languages: {len(language_mapping)}")
    print(f"{'*'*70}\n")
    
    for lang_code, lang_name in language_mapping.items():
        try:
            process_language(lang_code, lang_name, client)
        except Exception as e:
            print(f"\n[ERROR] Failed to process {lang_name} ({lang_code}): {e}")
            continue
    
    print(f"\n{'*'*70}")
    print(f"* ALL LANGUAGES PROCESSED!")
    print(f"{'*'*70}")


if __name__ == "__main__":
    main()
