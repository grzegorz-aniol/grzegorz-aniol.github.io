// Regenerate data/presets.json from Hugging Face: config.json plus the
// safetensors parameter count from the Hub API, converted with the same code
// the page uses. Run: node tools/fetch-presets.mjs
import { writeFile } from 'node:fs/promises';
import { fromHFConfig, explainHFCount } from '../js/model.js';
import { compute, DEFAULT_SCENARIO } from '../js/engine.js';

// [display name, Hub repo]. Gated originals are read from public mirrors.
const MODELS = [
  ['GPT-2 124M', 'openai-community/gpt2'],
  ['Llama 3.2 1B', 'unsloth/Llama-3.2-1B'],
  ['Llama 3.1 8B', 'unsloth/Meta-Llama-3.1-8B'],
  ['Mistral 7B v0.1', 'mistralai/Mistral-7B-v0.1'],
  ['Mixtral 8x7B', 'mistralai/Mixtral-8x7B-v0.1'],
  ['Qwen2.5 7B', 'Qwen/Qwen2.5-7B'],
  ['Qwen3 0.6B', 'Qwen/Qwen3-0.6B'],
  ['Qwen3 8B', 'Qwen/Qwen3-8B'],
  ['Qwen3 30B-A3B', 'Qwen/Qwen3-30B-A3B'],
  ['Gemma 2 9B', 'unsloth/gemma-2-9b'],
  ['Gemma 3 1B', 'unsloth/gemma-3-1b-it'],
  ['Phi-2 2.7B', 'microsoft/phi-2'],
  ['Phi-4 14B', 'microsoft/phi-4'],
  ['Pythia 6.9B', 'EleutherAI/pythia-6.9b'],
  ['Command R 35B', 'unsloth/c4ai-command-r-08-2024'],
  ['OLMo 2 7B', 'allenai/OLMo-2-1124-7B'],
  ['SmolLM3 3B', 'HuggingFaceTB/SmolLM3-3B'],
  ['LFM2 1.2B', 'LiquidAI/LFM2-1.2B'],
  ['LFM2 8B-A1B', 'LiquidAI/LFM2-8B-A1B'],
  ['DeepSeek-V2-Lite 16B', 'deepseek-ai/DeepSeek-V2-Lite'],
  ['DeepSeek-V3 671B', 'deepseek-ai/DeepSeek-V3'],
];

async function getJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${url}`);
  return res.json();
}

const presets = [];
for (const [name, repo] of MODELS) {
  const cfg = await getJson(`https://huggingface.co/${repo}/resolve/main/config.json`);
  const info = await getJson(`https://huggingface.co/api/models/${repo}`);
  const { arch, warnings } = fromHFConfig(cfg, name);
  const hf = info.safetensors?.total ?? null;
  const ours = compute(arch, DEFAULT_SCENARIO).totals.params;
  const { note: hf_note, unexplained } = explainHFCount(arch, hf, ours);
  if (unexplained) warnings.push(`Parameter count differs from Hugging Face by ${unexplained}.`);
  presets.push({ name, repo, arch, hf_params: hf, hf_note, warnings });
  console.log(`${name.padEnd(22)} ours=${ours} hf=${hf} ${hf === ours ? 'exact' : hf_note ? 'explained' : 'DIFF ' + (hf - ours)}`);
}
await writeFile(new URL('../data/presets.json', import.meta.url), JSON.stringify(presets, null, 1) + '\n');
