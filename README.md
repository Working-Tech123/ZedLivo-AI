# ZedLivo AI

ZedLivo is being rebuilt to meet a strict requirement: its AI model must be trained from random initialization and owned by this project.

## Current state

- Frontend: black, responsive ChatGPT-style interface deployed on Cloudflare Pages.
- Backend: Cloudflare Worker now reports that model training is in progress and rejects AI inference requests.
- Database: Supabase Auth/Postgres with private conversations, messages and memory tables protected by Row Level Security.
- Model work: see the training directory for the first random-initialized, byte-level Transformer training code.

## Strict model ownership rule

Do not connect or use any third-party pretrained model or third-party AI inference API in the ZedLivo product path. This includes pretrained chat, vision, image, speech, video or embedding models.

The current training code is a small text-only research baseline. No capable ZedLivo checkpoint has been trained yet. Until an owned checkpoint exists, the website intentionally does not route requests to another AI.

## Train the first owned model

1. Prepare original or properly licensed data in training/data/train.txt or training/data/train.jsonl.
2. Install PyTorch using its official instructions and install training/requirements.txt.
3. Run:

~~~bash
python -m training.train --data training/data/train.txt --steps 5000
~~~

4. Evaluate the checkpoint and record the exact dataset sources, licenses, configuration and metrics.
5. Only after quality and safety checks, build an inference server that loads this ZedLivo-owned checkpoint.

See training/README.md and training/data/README.md.

## Important limitations

- The first model is text-only and small; it cannot yet deliver GPT-6/Astra-level quality.
- Byte-level tokenization can encode all Unicode scripts, but language ability comes from the quality and balance of the training data.
- Image/video understanding and generation, speech recognition/synthesis, multi-speaker diarization and voice conversations require separate from-scratch model development and training.
- Free Colab resources are not guaranteed or unlimited. Do not use a free Colab runtime as a permanent public website backend.
- Never commit passwords, API tokens, Supabase secret/service_role keys or private credentials.
- The Supabase publishable key in the website is intended for a public browser client; all private data access must remain protected by RLS.
