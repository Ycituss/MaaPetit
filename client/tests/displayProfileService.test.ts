import { describe, expect, it, vi } from 'vitest';

const capture = vi.hoisted(() => vi.fn());
vi.mock('../src/services/obsycService', () => ({ obsycService: { captureFrameSize: capture } }));
import { displayProfileFromFrameSize, syncDisplayProfile } from '@/services/displayProfileService';

describe('displayProfileFromFrameSize', () => {
  it('uses the same bounded 16:10 window as game_view.py', () => {
    expect(displayProfileFromFrameSize(1920, 1200)).toBe('Fullscreen16x10');
    expect(displayProfileFromFrameSize(1152, 720)).toBe('Fullscreen16x10');
    expect(displayProfileFromFrameSize(1920, 1080)).toBe('Windowed16x9');
    expect(displayProfileFromFrameSize(3440, 1440)).toBe('Ultrawide');
  });

  it('rejects 4:3 and portrait windows instead of forcing 16:10', () => {
    expect(displayProfileFromFrameSize(1024, 768)).toBeNull();
    expect(displayProfileFromFrameSize(720, 1280)).toBeNull();
    expect(displayProfileFromFrameSize(3840, 1080)).toBeNull();
  });
});

it('reuses the one startup capture and leaves a missing frame blank on retry', async () => {
  capture.mockResolvedValueOnce({ width: 1920, height: 1080 }).mockResolvedValueOnce(null);
  const record = vi.fn();
  await syncDisplayProfile('demo', record);
  expect(capture).toHaveBeenCalledTimes(1);
  expect(record).toHaveBeenCalledWith('1920×1080');
  await syncDisplayProfile('demo', record);
  expect(capture).toHaveBeenCalledTimes(2);
  expect(record).toHaveBeenCalledTimes(1);
});
