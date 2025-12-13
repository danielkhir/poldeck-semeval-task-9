from google import genai
from google.genai import types
import pandas as pd 
## not used just in case we want to dive deeper later

data =pd.read_csv("../artifacts/data/subtask1/train/eng.csv")
client = genai.Client()

datainput = {}
variable = 0

for i in data.itertuples(index=False):
    if i[2] == 1:
        datainput[variable] = i[1]
        variable += 1
    if len(datainput) == 4:
        break
response = client.models.generate_content(
    model="gemini-2.5-flash",
    config=types.GenerateContentConfig(
        system_instruction="You are a helpful Data Creator. You will be provided with multiple examples of" \
        " data instances. They are all polarized comments. Create a new polarized comment based on the examples"\
        "and only Output your created example, nothing more" ,),
    contents=f"Example 1: {datainput[0]}\nExample 2: {datainput[1]}\nExample 3: {datainput[2]}\nExample 4: {datainput[3]}\nNew Example:"
)

print(response.text)
