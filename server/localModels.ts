import os from 'os';
import path from 'path';
import { sanitizeEvidencePassage } from '../src/rag/citationValidator.ts';

export const DEFAULT_LOCAL_CROSS_ENCODER_MODEL = 'Xenova/ms-marco-MiniLM-L-6-v2';
export const DEFAULT_LOCAL_EMBED_MODEL = 'Xenova/all-MiniLM-L6-v2';
export const LOCAL_EMBED_ENGINE_KEY = 'local-minilm-l6-v2';

type TransformersModule = typeof import('@huggingface/transformers');
let transformersModulePromise: Promise<TransformersModule> | null = null;

export function isServerlessRuntime(): boolean {
  return Boolean(
    process.env.VERCEL ||
      process.env.VERCEL_ENV ||
      process.env.AWS_LAMBDA_FUNCTION_NAME ||
      process.env.FUNCTION_TARGET
  );
}

export function isLocalModelsDisabled(): boolean {
  if (process.env.LOCAL_MODELS_DISABLED === 'true') return true;
  if (process.env.LOCAL_MODELS_DISABLED === 'false') return false;
  return isServerlessRuntime();
}

async function loadTransformersModule(): Promise<TransformersModule> {
  if (isLocalModelsDisabled()) {
    throw new Error('Local Hugging Face ONNX models are disabled in this runtime.');
  }
  if (!transformersModulePromise) {
    const pkgName = ['@huggingface', 'transformers'].join('/');
    transformersModulePromise = (import(/* @vite-ignore */ pkgName) as Promise<TransformersModule>).then(
      (mod) => {
        const cacheDir = process.env.HF_LOCAL_CACHE_DIR?.trim();
        if (cacheDir) {
          mod.env.cacheDir = path.resolve(cacheDir);
        } else if (isServerlessRuntime()) {
          mod.env.cacheDir = path.join(os.tmpdir(), 'hf-cache');
        }
        return mod;
      }
    );
  }
  return transformersModulePromise;
}

export function getLocalCrossEncoderModelId(): string {
  return process.env.LOCAL_CROSS_ENCODER_MODEL?.trim() || DEFAULT_LOCAL_CROSS_ENCODER_MODEL;
}

export function getLocalEmbedModelId(): string {
  return process.env.LOCAL_EMBED_MODEL?.trim() || DEFAULT_LOCAL_EMBED_MODEL;
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

interface CrossEncoderBundle {
  modelId: string;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  tokenizer: any;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  model: any;
}

let crossEncoderPromise: Promise<CrossEncoderBundle> | null = null;
let crossEncoderReady = false;
let crossEncoderLastError: string | null = null;

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let embedPipelinePromise: Promise<any> | null = null;
let embedPipelineReady = false;
let embedPipelineLastError: string | null = null;

export function getLocalModelRuntimeState() {
  return {
    disabled: isLocalModelsDisabled(),
    crossEncoder: {
      modelId: getLocalCrossEncoderModelId(),
      loaded: crossEncoderReady,
      lastError: crossEncoderLastError,
    },
    embedding: {
      modelId: getLocalEmbedModelId(),
      engineKey: LOCAL_EMBED_ENGINE_KEY,
      dimension: 384,
      loaded: embedPipelineReady,
      lastError: embedPipelineLastError,
    },
  };
}

async function getCrossEncoderBundle(): Promise<CrossEncoderBundle> {
  if (isLocalModelsDisabled()) {
    throw new Error('Local Hugging Face ONNX models disabled in this runtime.');
  }
  const modelId = getLocalCrossEncoderModelId();
  if (!crossEncoderPromise) {
    crossEncoderPromise = (async () => {
      try {
        const { AutoTokenizer, AutoModelForSequenceClassification } = await loadTransformersModule();
        const dtype = (process.env.LOCAL_MODEL_DTYPE?.trim() || 'q8') as 'q8' | 'fp32';
        const [tokenizer, model] = await Promise.all([
          AutoTokenizer.from_pretrained(modelId),
          AutoModelForSequenceClassification.from_pretrained(modelId, { dtype }),
        ]);
        crossEncoderReady = true;
        crossEncoderLastError = null;
        return { modelId, tokenizer, model };
      } catch (err) {
        crossEncoderReady = false;
        crossEncoderLastError = err instanceof Error ? err.message : String(err);
        crossEncoderPromise = null;
        throw err;
      }
    })();
  }
  return crossEncoderPromise;
}

async function getEmbeddingPipeline() {
  if (isLocalModelsDisabled()) {
    throw new Error('Local Hugging Face ONNX models disabled in this runtime.');
  }
  const modelId = getLocalEmbedModelId();
  if (!embedPipelinePromise) {
    embedPipelinePromise = (async () => {
      try {
        const { pipeline } = await loadTransformersModule();
        const dtype = (process.env.LOCAL_MODEL_DTYPE?.trim() || 'q8') as 'q8' | 'fp32';
        const extractor = await pipeline('feature-extraction', modelId, { dtype });
        embedPipelineReady = true;
        embedPipelineLastError = null;
        return extractor;
      } catch (err) {
        embedPipelineReady = false;
        embedPipelineLastError = err instanceof Error ? err.message : String(err);
        embedPipelinePromise = null;
        throw err;
      }
    })();
  }
  return embedPipelinePromise;
}

function withTimeout<T>(promise: Promise<T>, timeoutMs: number, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`${label} timed out after ${timeoutMs}ms.`));
    }, timeoutMs);
    promise.then(
      (val) => {
        clearTimeout(timer);
        resolve(val);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      }
    );
  });
}

/**
 * Genuine neural cross-encoder inference over (query, passage) pairs using
 * Xenova/ms-marco-MiniLM-L-6-v2 (or configured LOCAL_CROSS_ENCODER_MODEL).
 * Returns sigmoid-calibrated scores in [0, 1] alongside raw logits.
 */
export async function scorePairsWithLocalCrossEncoder(params: {
  query: string;
  passages: string[];
  timeoutMs?: number;
}): Promise<{
  scores: number[];
  rawLogits: number[];
  modelId: string;
  durationMs: number;
}> {
  const { query, passages } = params;
  const timeoutMs = params.timeoutMs ?? (Number(process.env.RERANK_TIMEOUT_MS) || 15000);
  if (passages.length === 0) {
    return { scores: [], rawLogits: [], modelId: getLocalCrossEncoderModelId(), durationMs: 0 };
  }

  const t0 = performance.now();
  const task = (async () => {
    const { modelId, tokenizer, model } = await getCrossEncoderBundle();
    const cleanedPassages = passages.map((p) => sanitizeEvidencePassage(p).slice(0, 1200));
    const queries = cleanedPassages.map(() => query);

    const encoded = tokenizer(queries, {
      text_pair: cleanedPassages,
      padding: true,
      truncation: true,
      max_length: 384,
    });
    const outputs = await model(encoded);
    const data = Array.from(outputs.logits.data as Float32Array | number[]);
    const rawLogits = data.slice(0, cleanedPassages.length).map((v) => Number(Number(v).toFixed(6)));
    const scores = rawLogits.map((logit) => Number(sigmoid(logit).toFixed(6)));
    return {
      scores,
      rawLogits,
      modelId,
      durationMs: Number((performance.now() - t0).toFixed(2)),
    };
  })();

  return withTimeout(task, timeoutMs, 'Local neural cross-encoder rerank');
}

/**
 * Genuine 384-d semantic dense embeddings via Xenova/all-MiniLM-L6-v2
 * (mean-pooled + L2-normalized). Isolated strictly from projection/Gemini indexes.
 */
export async function embedTextsWithLocalMiniLM(
  texts: string[],
  timeoutMs = Number(process.env.LOCAL_EMBED_TIMEOUT_MS) || 45000
): Promise<{
  embeddings: number[][];
  modelId: string;
  engineKey: string;
  dimension: number;
  durationMs: number;
}> {
  const modelId = getLocalEmbedModelId();
  if (texts.length === 0) {
    return {
      embeddings: [],
      modelId,
      engineKey: LOCAL_EMBED_ENGINE_KEY,
      dimension: 384,
      durationMs: 0,
    };
  }

  const t0 = performance.now();
  const task = (async () => {
    const extractor = await getEmbeddingPipeline();
    const batchSize = 16;
    const allVectors: number[][] = [];
    for (let i = 0; i < texts.length; i += batchSize) {
      const slice = texts.slice(i, i + batchSize).map((t) => (t.trim() ? t.slice(0, 2000) : 'empty'));
      const tensor = await extractor(slice, { pooling: 'mean', normalize: true });
      const dims = tensor.dims as number[];
      const dim = dims[dims.length - 1] || 384;
      const flat = Array.from(tensor.data as Float32Array | number[]);
      for (let row = 0; row < slice.length; row++) {
        allVectors.push(flat.slice(row * dim, (row + 1) * dim));
      }
    }
    const dimension = allVectors[0]?.length || 384;
    return {
      embeddings: allVectors,
      modelId,
      engineKey: LOCAL_EMBED_ENGINE_KEY,
      dimension,
      durationMs: Number((performance.now() - t0).toFixed(2)),
    };
  })();

  return withTimeout(task, timeoutMs, 'Local semantic MiniLM embedding');
}

export async function warmupLocalModels(): Promise<void> {
  if (isLocalModelsDisabled()) return;
  await Promise.allSettled([getCrossEncoderBundle(), getEmbeddingPipeline()]);
}
