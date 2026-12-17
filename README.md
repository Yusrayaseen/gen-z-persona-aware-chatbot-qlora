# Gen-Z Persona-Aware Chatbot (QLoRA + RAG)

Chat with five fictional characters (**Batman, Iroh, Sherlock Holmes, Alfred Pennyworth and Master Shifu**), each with its own system prompt, retrieval index and LoRA adapter, plus a Gen-Z slang mode you can switch on or off.

*Natural Language Processing Lab project · BSAI-6(A) · Bahria University, Karachi Campus · Built with Llama*

## Features

- **QLoRA fine-tuning** of `meta-llama/Llama-3.2-3B-Instruct`, with one adapter per character
- **Retrieval-augmented generation** using TF-IDF, cosine similarity and query expansion
- **Character control** through profile-based system prompts and a forbidden-words filter
- **Gen-Z slang transformation** with per-character intensity (538 trigger rules)
- **Gradio web interface** with character themes and multi-turn history

## How It Works

```text
User message
  -> classify (greeting / farewell / small talk / question)
  -> questions only: retrieve related character lines (TF-IDF)
  -> build prompt (character profile + retrieved lines + history)
  -> generate (Llama 3.2 3B + character adapter)
  -> filter forbidden words -> optional Gen-Z transform
```

Greetings, farewells and small talk are answered from a predefined response bank.

## Tech Stack

Python · PyTorch · Transformers · PEFT · TRL · bitsandbytes · scikit-learn · Gradio · Hugging Face Hub

## Dataset

| Source (per character) | Examples |
|---|---|
| Question and answer pairs | 200 |
| Dialogue lines matched to category questions | 150 |
| Signature phrases | 5 to 7 |
| **Total** | **355 to 357** (90% train, 10% validation) |

## Training

| Setting | Value |
|---|---|
| Quantization | 4-bit NF4 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Trainable parameters | 24.3M (1.33%) |
| Epochs | 3 |
| Learning rate | 2e-4 |
| Effective batch size | 8 |
| Hardware | Tesla T4 |

| Character | Train loss (epoch 3) | Validation loss (epoch 3) |
|---|---|---|
| Batman | 0.162 | 0.234 |
| Iroh | 0.156 | 0.216 |
| Sherlock | 0.147 | 0.224 |
| Alfred | 0.137 | 0.260 |
| Shifu | 0.124 | 0.230 |

## Repository Structure

```text
├── genz_chatbot_training.ipynb    # Data preparation and QLoRA training
├── genz_chatbot_inference.ipynb   # Model loading, RAG, slang transform, Gradio app
├── report.pdf                     # Project report
├── .env.example                   # Template for the Hugging Face token
└── .gitignore
```

## Running the Project

The trained adapters and the source Google Sheets are **private**, so the notebooks cannot be run end to end without access. The code and report are available for review.

With access:

1. Request access to [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) on Hugging Face.
2. Open a notebook in Google Colab or Kaggle with a T4 GPU.
3. Add your token as a secret named `HF_TOKEN`. For a local `.env` setup of the inference notebook, copy `.env.example` to `.env`.
4. Run the cells in order.




## Team

Waqar M Azeem · Yusra Yaseen · Maira Muqadas
