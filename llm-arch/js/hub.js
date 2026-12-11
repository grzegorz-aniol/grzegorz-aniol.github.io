// Hugging Face Hub: list an owner's models and keep only full-precision language models.

// Natural order: numbers inside names compare as numbers (Qwen3-4B < Qwen3-14B), case ignored.
const collator = new Intl.Collator('en', { numeric: true, sensitivity: 'base' });
export const naturalCompare = (a, b) => collator.compare(a, b);

export const OWNERS = ['Qwen', 'unsloth', 'speakleash', 'SlayerLab', 'LiquidAI'].sort(naturalCompare);

// Quantized or converted copies: the full model lives in another repo.
const QUANTIZED = /gguf|gptq|awq|exl2|mlx|bnb|[-_.](2|3|4|5|6|8)bit|int4|int8|w4a16|w8a8|fp8|nvfp4|mxfp4|nf4|onnx|openvino/i;
const LM_PIPELINES = new Set(['text-generation', 'image-text-to-text', 'text2text-generation']);
const NOT_A_MODEL = new Set(['tokenizer', 'peft', 'lora', 'adapter', 'dataset']);
// Families the calculator cannot express (tags or repo names).
const UNSUPPORTED = /lfm|mamba|jamba|rwkv|xlstm|bdh|linear-attention|deepseek[-_]?v3|deepseek[-_]?r1|kimi/i;
// Not text LLMs even when tagged text-generation: speech, embeddings, vision-language, omni.
const NOT_LLM = /tts|asr|speech|audio|embed|rerank|[-_]vl([-_]|$)|omni|ocr|image|vision/i;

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
      unsupported: UNSUPPORTED.test(name) || tags.some((t) => UNSUPPORTED.test(t)),
    });
  }
  return out;
}

export async function fetchOwnerModels(owner) {
  const q = new URLSearchParams({ author: owner, limit: '1000', sort: 'downloads', direction: '-1' });
  for (const f of ['pipeline_tag', 'tags', 'safetensors', 'gated', 'downloads']) q.append('expand[]', f);
  const res = await fetch(`https://huggingface.co/api/models?${q}`);
  if (!res.ok) throw new Error(`Hugging Face: HTTP ${res.status}`);
  const raw = await res.json();
  return { total: raw.length, models: filterOwnerModels(raw) };
}

// What the model list shows: optionally text LLMs only, then the `top` most downloaded (0 = all),
// displayed in natural name order.
export function selectModels(models, { llmOnly = true, top = 30 } = {}) {
  const pool = llmOnly ? models.filter((m) => m.llm) : models;
  const popular = [...pool].sort((a, b) => b.downloads - a.downloads);
  const shown = (top ? popular.slice(0, top) : popular).sort((a, b) => naturalCompare(a.name, b.name));
  return { matching: pool.length, shown };
}

// 1234567 -> "1.2M"
export function fmtDownloads(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}
