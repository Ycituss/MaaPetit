import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createServer } from 'vite';

const args = process.argv.slice(2);
const vite = args.includes('--no-web') ? undefined : await createServer();
try {
  await vite?.listen();
  const daemon = spawn('cargo', [
    'run', '--locked', '--manifest-path', 'src-tauri/Cargo.toml',
    '-p', 'obsyc-daemon', '--', ...args,
  ], { stdio: 'inherit' });
  // A terminal interrupt reaches the entire foreground process group.
  process.once('SIGINT', () => {});
  const [code, signal] = await once(daemon, 'exit');
  process.exitCode = code ?? (signal === 'SIGINT' ? 130 : 1);
} finally {
  await vite?.close();
}
// Vite plugins can retain handles after the listening socket closes.
process.exit(process.exitCode);
