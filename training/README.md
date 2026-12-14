# ZedLivo model: from-scratch training

This directory starts a genuinely new language model. It does not load Llama, Qwen, GLM, Gemma, GPT or any other pretrained checkpoint.

## What is included

- Decoder-only causal Transformer.
- Byte-level UTF-8 tokenizer with 258 IDs (256 bytes plus BOS and EOS).
- Random weight initialization.
- Training loop that learns only from the corpus you supply.
- Basic generation script for your own saved checkpoint.

This starter architecture is a research baseline, not a GPT-6-class model. A small model trained on a small corpus will have very limited language ability.

## Prepare data

Create training/data/train.txt using original or properly licensed text, or create training/data/train.jsonl. Example JSONL rows:

~~~json
{"text":"Assalamualaikum! Mera naam ZedLivo hai."}
{"text":"The quick brown fox jumps over the lazy dog."}
{"text":"A = pi times r squared is the area of a circle."}
~~~

These are format examples, not a sufficient training dataset.

## Train

Install PyTorch, then run:

~~~bash
pip install -r training/requirements.txt
python -m training.train --data training/data/train.txt --steps 5000
~~~

For an initial hardware check use torch.cuda.is_available() and nvidia-smi. Free hosted GPU resources are not guaranteed.

## Generate

After a checkpoint exists:

~~~bash
python -m training.generate --checkpoint checkpoints/zedlivo-small.pt --prompt "Assalamualaikum"
~~~

## Critical limitations

1. This trains a small text-only model from random initialization. It does not yet provide image/video/audio perception or generation.
2. A tokenizer can represent any Unicode script, but multilingual competence requires a large, diverse and balanced dataset.
3. Serious general-purpose pretraining requires considerably more compute than fine-tuning a pretrained model. See the Hugging Face course on [training a causal language model from scratch](https://huggingface.co/docs/course/chapter7/6).
4. Do not connect an external AI API or pretrained model to the product inference path. Add serving only after ZedLivo owns and tests a trained checkpoint.
5. Maintain a manifest of dataset sources, licenses, training runs, checkpoints and evaluation results.
