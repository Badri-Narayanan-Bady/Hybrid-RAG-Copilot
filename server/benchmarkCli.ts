import 'dotenv/config';
import fs from 'fs';
import path from 'path';
import { loadSampleKnowledgeBase, runComparativeBenchmark } from './ragPipeline.ts';

async function main() {
  const workspaceId = 'cli_benchmark_ws';
  console.log('Loading sample knowledge base...');
  await loadSampleKnowledgeBase(workspaceId);

  const includeGen = process.argv.includes('--with-llm');
  console.log(`Running comparative benchmark (includeGenerationEval=${includeGen})...`);

  const report = await runComparativeBenchmark({
    workspaceId,
    includeGenerationEval: includeGen,
  });

  console.log(`\nReport ID: ${report.reportId}`);
  console.log(`Dataset: ${report.datasetVersion}`);
  console.log(`Embedding Engine: ${report.embeddingEngine}`);
  console.log(`Judge Model: ${report.judgeModel ?? 'Unavailable'}\n`);

  console.table(
    report.summaries.map((s) => ({
      Config: s.configId,
      'Recall@3': s.recallAt3,
      'Recall@5': s.recallAt5,
      'Recall@10': s.recallAt10,
      'Hit@5': s.hitRateAt5,
      MRR: s.mrr,
      'nDCG@10': s.ndcgAt10,
      'Latency(ms)': Number((s.avgRetrievalLatencyMs + s.avgRerankingLatencyMs).toFixed(2)),
      Faithfulness: s.faithfulnessEstimate ?? 'Unavailable',
    }))
  );

  const outDir = path.resolve(process.cwd(), 'storage', 'evaluation_results');
  fs.mkdirSync(outDir, { recursive: true });
  const outJson = path.join(outDir, `${report.reportId}.json`);
  fs.writeFileSync(outJson, JSON.stringify(report, null, 2));
  console.log(`Saved benchmark JSON report to ${outJson}`);
}

main().catch((err) => {
  console.error('Benchmark failed:', err);
  process.exit(1);
});
