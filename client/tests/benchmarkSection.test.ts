import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, expect, it } from 'vitest';
import {
  BenchmarkSection,
  benchmarkErrorMessage,
  selectedDirectMLDevice,
} from '@/features/settings/system/BenchmarkSection';
import { resolveSettingsTarget, settingsPages } from '@/features/settings/navigation';

const STORAGE_KEY = 'obsyc.inference-benchmark.v1';

const report = {
  schema_version: 1,
  tool: 'obsyc.benchmark',
  generated_at: '2026-12-23T19:00:00+08:00',
  environment: {
    app_version: '0.3.0-beta.4',
    python: '3.12.10',
    platform: 'Windows-11',
    processor: 'Test Ryzen CPU',
    cpu_count: 16,
    onnxruntime: '1.19.2',
  },
  options: { iterations: 20, warmup: 3, models: ['fish_det', 'inland_seg_v7'] },
  backends: {
    cpu: {
      backend: 'cpu',
      models: [
        {
          key: 'fish_det', label: '鱼影检测', relative_path: 'resource/model/fish/fish_det.onnx',
          shape: [1, 3, 384, 640], requested_backend: 'cpu', ok: true, iterations: 20, warmup: 3,
          load_ms: 200, mean_ms: 30, p50_ms: 30, p95_ms: 34, p99_ms: 35, min_ms: 28, max_ms: 36,
          actual_backend: 'ort:cpu', device: 'cpu', execution_provider: 'CPUExecutionProvider',
        },
        {
          key: 'inland_seg_v7', label: '鱼塘白线分割 v7', relative_path: 'resource/model/inland/inland_seg.onnx',
          shape: [1, 3, 288, 480], requested_backend: 'cpu', ok: true, iterations: 20, warmup: 3,
          load_ms: 50, mean_ms: 20, p50_ms: 20, p95_ms: 22, p99_ms: 23, min_ms: 18, max_ms: 24,
          actual_backend: 'ort:cpu', device: 'cpu', execution_provider: 'CPUExecutionProvider',
        },
      ],
      summary: {
        pond_vision_ms: 50,
        pond_grade: '良好',
        pond_grade_key: 'good',
        thresholds_ms: { excellent: 40, good: 75, average: 120 },
      },
      warnings: [],
    },
    directml: {
      backend: 'directml',
      models: [
        {
          key: 'fish_det', label: '鱼影检测', relative_path: 'resource/model/fish/fish_det.onnx',
          shape: [1, 3, 384, 640], requested_backend: 'directml', ok: true, iterations: 20, warmup: 3,
          load_ms: 2600, mean_ms: 8, p50_ms: 8, p95_ms: 10, p99_ms: 11, min_ms: 7, max_ms: 12,
          actual_backend: 'ort:dml:0', device: 'DirectML GPU 0 - Test GPU',
          execution_provider: 'DmlExecutionProvider',
        },
      ],
      summary: {},
      warnings: [],
    },
  },
  comparison: [
    { key: 'fish_det', label: '鱼影检测', cpu_p50_ms: 30, directml_p50_ms: 8, speedup: 3.75, faster: 'directml' },
    { key: 'inland_seg_v7', label: '鱼塘白线分割 v7', cpu_p50_ms: 20, directml_p50_ms: null, speedup: null, faster: 'fallback' },
  ],
};

afterEach(() => {
  delete (globalThis as { window?: unknown }).window;
});

it('appears in settings navigation and search resolution', () => {
  const pages = settingsPages(true, true);
  expect(pages.find((page) => page.id === 'benchmark')).toMatchObject({ group: 'system', icon: 'gauge' });
  expect(resolveSettingsTarget('benchmark')).toEqual({ section: 'benchmark', anchor: undefined });
});

it('renders the empty benchmark entry before any run', () => {
  const html = renderToStaticMarkup(createElement(BenchmarkSection));
  expect(html).toContain('id="section-benchmark"');
  expect(html).toContain('Inference Benchmark');
  expect(html).toContain('Run benchmark');
  expect(html).toContain('No benchmark results yet');
  expect(html).not.toContain('benchmark.description');
});

it('renders saved CPU, DirectML and comparison results', () => {
  (globalThis as { window?: unknown }).window = {
    localStorage: { getItem: (key: string) => (key === STORAGE_KEY ? JSON.stringify(report) : null) },
  };
  const html = renderToStaticMarkup(createElement(BenchmarkSection));
  expect(html).toContain('Test Ryzen CPU');
  expect(html).toContain('1.19.2');
  expect(html).toContain('50.00');
  expect(html).toContain('Good');
  expect(html).toContain('Fish detection');
  expect(html).toContain('Pond line segmentation v7');
  expect(html).toContain('DirectML GPU 0 - Test GPU');
  expect(html).toContain('DirectML comparison');
  expect(html).toContain('3.75x');
  expect(html).toContain('DirectML faster');
  expect(html).toContain('CPU fallback (not comparable)');
  expect(html).not.toContain('benchmark.models.fish_det');
});

it('reads an explicit DirectML inference device from global settings', () => {
  expect(selectedDirectMLDevice({})).toBeUndefined();
  expect(selectedDirectMLDevice({ DirectMLDevice: { type: 'input', values: { device: 'auto' } } })).toBeUndefined();
  expect(selectedDirectMLDevice({ DirectMLDevice: { type: 'input', values: { device: '  gpu-id  ' } } })).toBe('gpu-id');
});

it('extracts safe error messages from Web API JSON responses', () => {
  const raw = 'API POST /system/inference-benchmark failed (409): {"error":{"code":"busy","message":"已有推理性能测试正在运行，请等待当前测试完成。"}}';
  expect(benchmarkErrorMessage(new Error(raw))).toBe('已有推理性能测试正在运行，请等待当前测试完成。');
  expect(benchmarkErrorMessage(new Error('plain failure'))).toBe('plain failure');
});
