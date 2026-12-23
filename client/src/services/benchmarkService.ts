import { command } from '@/services/hostClient';
import type { BenchmarkReport, InferenceBenchmarkBackend } from '@/types/benchmark';

export interface RunInferenceBenchmarkRequest {
  backend: InferenceBenchmarkBackend;
  iterations: number;
  warmup: number;
}

export function runInferenceBenchmark(request: RunInferenceBenchmarkRequest): Promise<BenchmarkReport> {
  return command<BenchmarkReport>('run_inference_benchmark', '/system/inference-benchmark', {
    backend: request.backend,
    iterations: request.iterations,
    warmup: request.warmup,
  });
}
