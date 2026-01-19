import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Load the model and tokenizer
def load_translation_model():
    model_name = "Helsinki-NLP/opus-mt-mul-en"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return model, tokenizer

# Function to translate text
def translate_text(model, tokenizer, text):
    inputs = tokenizer.encode(text, return_tensors="pt", truncation=True, max_length=512)
    outputs = model.generate(inputs, max_length=512, num_beams=4, early_stopping=True)
    translated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return translated_text

# Translate CSV
def translate_csv(input_csv, output_csv):
    # Load the data
    data = pd.read_csv(input_csv)

    # Check if 'text' column exists
    if 'text' not in data.columns:
        raise ValueError("Input CSV must have a 'text' column containing text to translate.")

    # Load model and tokenizer
    model, tokenizer = load_translation_model()

    # Translate each text row
    data['translated_text'] = data['text'].apply(lambda x: translate_text(model, tokenizer, x))

    # Save the output to a new CSV
    data.to_csv(output_csv, index=False)
    print(f"Translation completed. Translated file saved as {output_csv}")

# Example usage
# translate_csv("input.csv", "output.csv")
