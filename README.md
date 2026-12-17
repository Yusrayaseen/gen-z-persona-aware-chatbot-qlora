# Gen-Z Style Persona-Aware Chatbot using QLoRA

**Fine-Tuned Large Language Models for Fictional Character Simulation**

A multi-character conversational AI system that lets users talk with five fictional characters — **Batman, Iroh, Sherlock Holmes, Alfred Pennyworth, and Master Shifu** — each with distinct personality traits, speech patterns, and a toggleable Gen-Z slang transformation.

> **Course:** Natural Language Processing Lab · BSAI-6(A) · Bahria University, Karachi Campus

## How It Works

- **Base model:** `meta-llama/Llama-3.2-3B-Instruct`, loaded in 4-bit NF4 quantization.
- **Parameter-efficient fine-tuning:** QLoRA with LoRA rank 16, alpha 32, dropout 0.05, targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`.
- **Training data:** curated Q&A pairs, categorized dialogue lines, and signature phrases per character (about 355–357 examples per character), assembled from character profiles.
- **Retrieval-Augmented Generation (RAG):** retrieved character context is added to the prompt to ground responses.
- **Post-processing:** a forbidden-words filter and a dynamic Gen-Z slang transformation pipeline.
- **Interface:** an interactive Gradio app with character-themed styling and real-time Gen-Z slang toggling.
- **Persistent adapters:** trained character adapters are pushed to private Hugging Face Hub repositories (`Yusra138/<character>-chatbot-v2`) and reloaded for inference.

## Repository Structure

```text
.
├── genz_chatbot_training.ipynb     # Data prep, QLoRA fine-tuning and pushing adapters to Hugging Face Hub
├── genz_chatbot_inference.ipynb    # Loads the five character models and launches the Gradio chatbot
├── report.pdf                      # Project paper / report
├── .env.example                    # Template for local environment variables (no real secrets)
├── .gitignore                      # Ignores .env, caches, datasets, weights and notebooks checkpoints
└── README.md
```

## Hugging Face Authentication (Important)

The original notebooks contained a hard-coded Hugging Face token in notebook cells and saved outputs. **Those credentials have been removed from this repository.** All authentication now goes through the `HF_TOKEN` environment variable:

```python
hf_token = os.getenv("HF_TOKEN", "").strip()
```

### Local setup

1. Create a virtual environment and install the notebook dependencies (they are also installed by the first notebook cell):

   ```bash
   pip install transformers accelerate peft trl datasets huggingface_hub bitsandbytes scikit-learn sentencepiece protobuf einops python-dotenv gradio gspread
   ```

2. Copy the template and add your own token:

   ```bash
   copy .env.example .env      # Windows
   # cp .env.example .env      # macOS / Linux
   ```

3. Open `.env` and set:

   ```env
   HF_TOKEN=hf_your_actual_token_here
   ```

   `.env` is listed in `.gitignore` and must **never** be committed.

### Google Colab

Add `HF_TOKEN` in **Colab → Secrets** (enable notebook access). The login cells read it from `google.colab.userdata` when the environment variable is not set.

### Kaggle

Add `HF_TOKEN` in **Kaggle → Add-ons → Secrets**. The training notebook reads it through `UserSecretsClient` when the environment variable is not set.

If no token is found anywhere, the notebook asks for it with `getpass`, which keeps it out of saved cell outputs.

### If you ever exposed a token

Revoke it immediately at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), create a new one, and update your local `.env` / Colab / Kaggle secrets. Deleting a token from a file does not invalidate it.

## Running the Notebooks

1. **Training:** open `genz_chatbot_training.ipynb` in Kaggle (GPU T4 recommended) or Colab, set `HF_TOKEN`, and run the cells in order. Adapters are saved under `/kaggle/working/chatbot_models` and pushed to the Hub.
2. **Inference / demo:** open `genz_chatbot_inference.ipynb` in Colab or Kaggle, set `HF_TOKEN`, run all cells, and open the Gradio share link.

> Dataset source note: the notebooks assemble training data from Google Sheets (`gspread`) and character-profile tables. Update the sheet IDs / data sources if your own copies are not accessible.

## Results (from the report)

- QLoRA fine-tuning on 355–357 carefully constructed examples per character produced recognizable persona alignment in a 3B-parameter model.
- The RAG component returned semantically relevant context in roughly 70% of verbose-mode test cases.
- The forbidden-words filter showed no observed violations, and the Gen-Z transformation produced natural-sounding slang for high-intensity characters.

## Authors

- Waqar M Azeem
- **Yusra Yaseen**
- Maira Muqadas
