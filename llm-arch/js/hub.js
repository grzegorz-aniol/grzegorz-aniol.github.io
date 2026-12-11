// Hugging Face Hub: list an owner's models and keep only full-precision language models.

import { LocError } from './i18n.js';
import { UNSUPPORTED_TYPES, unsupportedListing } from './model.js';

// Natural order: numbers inside names compare as numbers (Qwen3-4B < Qwen3-14B), case ignored.
const collator = new Intl.Collator('en', { numeric: true, sensitivity: 'base' });
export const naturalCompare = (a, b) => collator.compare(a, b);

export const OWNERS = ['Qwen', 'unsloth', 'speakleash', 'SlayerLab', 'LiquidAI'].sort(naturalCompare);

// Quantized or converted copies: the full model lives in another repo.
const QUANTIZED = /gguf|gptq|awq|exl2|mlx|bnb|[-_.](2|3|4|5|6|8)bit|int4|int8|w4a16|w8a8|fp8|nvfp4|mxfp4|nf4|onnx|openvino/i;
const LM_PIPELINES = new Set(['text-generation', 'image-text-to-text', 'text2text-generation']);
const NOT_A_MODEL = new Set(['tokenizer', 'peft', 'lora', 'adapter', 'dataset']);
// Repo names of families the loader rejects, for repos whose listing carries no model_type.
const UNSUPPORTED_NAME = /lfm|mamba|rwkv|xlstm|linear-attention/i;
// Not standalone text LLMs even when tagged text-generation: speech, embeddings, vision-language,
// omni, and draft models for speculative decoding.
const NOT_LLM = /tts|asr|speech|audio|embed|rerank|[-_]vl([-_]|$)|omni|ocr|image|vision|dflash|[-_]draft|eagle/i;

// The loader's own deny-list decides, by model_type from the listing or from the repo tags.
function isUnsupported(m, name, tags) {
  const mt = m.config?.model_type ?? tags.find((t) => t === 'granitemoehybrid' || UNSUPPORTED_TYPES.test(t));
  if (mt) return unsupportedListing(mt, name);
  return UNSUPPORTED_NAME.test(name);
}

// raw: entries of GET /api/models?author=... with pipeline_tag, tags, safetensors, gated expanded.
export function filterOwnerModels(raw) {
  const out = [];
  for (const m of raw) {
    const tags = m.tags ?? [];
    const name = m.id.split('/')[1];
    if (QUANTIZED.test(name)) continue;
    if (tags.some((t) => NOT_A_MODEL.has(t))) continue;
    if (m.pipeline_tag && !LM_PIPELINES.has(m.pipeline_tag)) continue;
    const hasWeights = tags.includes('safetensors') || tags.includes('pytorch') || m.safetensors?.total;
    if (!hasWeights) continue;
    out.push({
      id: m.id,
      name,
      llm: m.pipeline_tag === 'text-generation' && !NOT_LLM.test(name),
      downloads: m.downloads ?? 0,
      params: m.safetensors?.total ?? null,
      gated: Boolean(m.gated),
      unsupported: isUnsupported(m, name, tags),
    });
  }
  return out;
}

export async function fetchOwnerModels(owner) {
  const q = new URLSearchParams({ author: owner, limit: '1000', sort: 'downloads', direction: '-1' });
  for (const f of ['pipeline_tag', 'tags', 'safetensors', 'gated', 'downloads', 'config']) q.append('expand[]', f);
  const res = await fetch(`https://huggingface.co/api/models?${q}`);
  if (!res.ok) throw new LocError('Hugging Face: HTTP {status}', { status: res.status });
  const raw = await res.json();
  // The API returns at most `limit` repos: say so instead of presenting it as the total.
  return { total: raw.length, capped: raw.length >= 1000, models: filterOwnerModels(raw) };
}

// What the model list shows: optionally text LLMs only, then the `top` most downloaded (0 = all),
// displayed in natural name order.
export function selectModels(models, { llmOnly = true, top = 30 } = {}) {
  const pool = llmOnly ? models.filter((m) => m.llm) : models;
  const popular = [...pool].sort((a, b) => b.downloads - a.downloads);
  const shown = (top ? popular.slice(0, top) : popular).sort((a, b) => naturalCompare(a.name, b.name));
  return { matching: pool.length, shown };
}
