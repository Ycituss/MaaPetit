export type InferenceBenchmarkBackend = 'cpu' | 'directml' | 'both';
export type InferenceBenchmarkResultBackend = 'cpu' | 'directml';
export type InferenceGradeKey = 'excellent' | 'good' | 'average' | 'slow';

export interface BenchmarkEnvironment {
  app_version: string;
  python: string;
  platform: string;
  processor: string;
  cpu_count: number;
  onnxruntime: string;
  onnxruntime_path: string;
  models_dir: string;
}

export interface BenchmarkModelResult {
  key: string;
  label: string;
  relative_path: string;
  shape: number[];
  requested_backend: string;
  ok: boolean;
  iterations: number;
  warmup: number;
  load_ms?: number;
  mean_ms?: number;
  p50_ms?: number;
  p95_ms?: number;
  p99_ms?: number;
  min_ms?: number;
  max_ms?: number;
  actual_backend?: string;
  device?: string;
  execution_provider?: string;
  error?: string;
}

export interface BenchmarkSummary {
  pond_vision_ms?: number;
  pond_grade?: string;
  pond_grade_key?: InferenceGradeKey;
  coastal_vision_ms?: number;
  inland_v7_ms?: number;
  inland_v4_ms?: number;
  thresholds_ms?: {
    excellent: number;
    good: number;
    average: number;
  };
}

export interface BenchmarkBackendReport {
  backend: InferenceBenchmarkResultBackend;
  models: BenchmarkModelResult[];
  summary: BenchmarkSummary;
  warnings: string[];
}

export interface BenchmarkComparisonItem {
  key: string;
  label: string;
  cpu_p50_ms: number;
  directml_p50_ms: number;
  speedup: number;
  faster: 'directml' | 'cpu' | 'similar';
}

export interface BenchmarkReport {
  schema_version: number;
  tool: string;
  generated_at: string;
  root: string;
  environment: BenchmarkEnvironment;
  options: {
    iterations: number;
    warmup: number;
    models: string[];
  };
  backends: Partial<Record<InferenceBenchmarkResultBackend, BenchmarkBackendReport>>;
  comparison: BenchmarkComparisonItem[];
}
