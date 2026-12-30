# CHEX - Document Intelligence

Code for fine-tuning Qwen3.5-9B with LoRA so that, asked about a contract or bank statement, it says whether the
answer is **GROUNDED** in the document, **ABSENT**, or (contracts) **CONTRADICTS_PRIOR** instead of inventing one.
Built for the AMD Fine-Tuning Hackathon (Track 2), targeting MI300X / ROCm.

**Status: hackathon prototype.** Data, training, evaluation and demo code are here; model weights and benchmark
results are not. No accuracy numbers have been published. The base-model column in `eval/compare_baseline.py` is
hardcoded; the run that produced it is not recorded in this repository.

![The demo: a contract, a question, and the quoted words marked in yellow](docs/demo.jpg)

*The answer in this picture was written by hand to show the layout. The marking is real: the demo looks the quote up in
the document, and says "Not confirmed" when it isn't there.*

## Output format

```json
{
  "question": "Does this contract include a limitation of liability clause?",
  "label": "GROUNDED",
  "answer": "Licensor's total cumulative liability shall not exceed $50,000",
  "citation": "LICENSOR'S TOTAL CUMULATIVE LIABILITY ... SHALL NOT EXCEED FIFTY THOUSAND DOLLARS ($50,000)",
  "reasoning": "The contract explicitly includes a $50,000 liability cap in Section 5."
}
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env    # HF_TOKEN, WANDB_API_KEY (both optional for local runs)
```

On AMD, install ROCm PyTorch first, then `pip install -r requirements_rocm.txt` (notes inside that file).

## Contract pipeline

```bash
python data/01_download_cuad.py          # CUAD QA rows from HuggingFace (chenghao/cuad_qa)
python data/02_perturb_and_generate.py --use_contradicts_prior   # labels by deterministic perturbation
python data/03_build_dataset.py          # stratified 80/10/10 split
python training/train.py                 # needs a GPU; settings in training/config.yaml
python eval/benchmark.py --model_path ./checkpoints/final
python eval/compare_baseline.py --finetuned_model_path ./checkpoints/final
```

Steps 2 and 3 were run on synthetic input. Download, training and evaluation are untested in this cleanup.

## Bank statements

`data/bank_statement/` builds a dataset from two HuggingFace datasets, `training/bank_train.py` trains on it,
and `serving/bank_statement.py` parses PDF, CSV, TXT, XLSX and OFX/QFX files.

## Serving and demo

Both talk to an MLX (OpenAI-compatible) server given by `MLX_SERVER_URL`.

```bash
uvicorn serving.api_server:app   # POST /api/contract/analyse, /api/bank/analyse; no authentication
python demo/app.py               # Gradio UI (pip install -r demo/requirements.txt)
python -m unittest demo/test_demo.py eval/test_scoring.py
```

The demo sends the text you give it to that server, and deletes uploaded files after about an hour.

`merge_and_convert.py` merges the LoRA adapter and uploads a GGUF. Its conversion step passes `q4_k_m` to
llama.cpp's HF converter, which does not produce that format; quantize with `llama-quantize` instead.

## Layout

```
data/       dataset download, labelling, splitting; pydantic schemas
training/   LoRA training and prompts
eval/       metrics, benchmark, comparison
serving/    FastAPI server and inference clients
demo/       Gradio app and sample documents
```

## License

The author states Apache 2.0.
