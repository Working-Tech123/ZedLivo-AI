# ZedLivo AI

A black, responsive AI chat website backed by Supabase Auth/Postgres and a Cloudflare Worker using Workers AI.

## Current MVP features
- Supabase email/password authentication
- Private conversations and messages protected by Row Level Security
- Multilingual text chat (including Roman Urdu/Hinglish), coding, maths and science via GLM-4.7-Flash
- Image analysis through Llama 4 Scout
- Text-to-image generation through FLUX.1 Schnell
- Sampled-frame video analysis (up to 6 sampled frames)
- Browser speech recognition and speech synthesis for voice conversations
- Whisper fallback transcription in browsers without Web Speech Recognition

## Architecture
- Frontend: static HTML/CSS/JavaScript hosted on Cloudflare Pages
- Auth/database: Supabase project `zedlivo-ai` (Mumbai region)
- AI API: Cloudflare Worker `zedlivo-api`
- Voice/avatar video generation: HeyGen API integration is not configured yet. The ChatGPT HeyGen connector does not automatically provide credentials to this standalone website.
- Multi-speaker diarization / speaker identity recognition is not implemented yet. Voice transcription is not identity verification.

## Deploy
Cloudflare Pages project is connected to this GitHub repository. Build command: blank (static site). Build output directory: `/`.

## Security notes
- The Supabase publishable key in `index.html` is intended for public browser clients. Access is restricted by RLS policies.
- Never place Supabase secret/service_role keys, Cloudflare API tokens, or HeyGen API secrets in browser code.
- The Worker currently allows the expected Pages origin and localhost dev origins.
- Configure Supabase email auth, allowed redirect URLs, and production domains before public launch.

## Limitations
- Workers AI usage and model access follow the Cloudflare plan and model availability; it is not unlimited or a GPT-6 parity claim.
- The first voice interface is browser-based turn-taking, not an always-on telephone/PSTN call.
- Video understanding samples frames; it does not interpret every frame or guarantee exact event timelines.
