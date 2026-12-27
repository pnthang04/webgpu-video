// Run the benchmark page in a separate, temporary Chrome and print the JSON report.
//
//   npm run dev            (in another terminal)
//   node scripts/bench.mjs [--gpu high|low|software] [--url http://127.0.0.1:5199/bench.html] [--out file.json]
//
// On laptops with two GPUs, Chrome on Windows usually picks the integrated one. `--gpu high` asks
// for the discrete one without changing any Chrome or Windows setting. `--gpu software` needs no GPU at
// all, for checking the shaders in CI:
//
//   node scripts/bench.mjs --gpu software --url http://127.0.0.1:5199/tune.html#check
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

const { values } = parseArgs({
  options: {
    gpu: { type: 'string', default: 'high' },
    url: { type: 'string', default: 'http://127.0.0.1:5199/bench.html' },
    out: { type: 'string' },
  },
});
const chrome = [
  process.env.CHROME_PATH,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  '/usr/bin/google-chrome',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
].find((path) => path && existsSync(path));
if (!chrome) throw new Error('Chrome not found. Set CHROME_PATH.');

const gpuFlags = {
  high: ['--force_high_performance_gpu'],
  low: ['--force_low_power_gpu'],
  software: ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader', '--use-webgpu-adapter=swiftshader'],
}[values.gpu];
if (!gpuFlags) throw new Error('--gpu must be high, low or software');

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const profile = mkdtempSync(join(tmpdir(), 'webgpu-bench-'));
const browser = spawn(chrome, [
  '--headless=new',
  '--remote-debugging-port=0',
  `--user-data-dir=${profile}`,
  '--no-first-run',
  ...gpuFlags,
  values.url,
]);

try {
  const portFile = join(profile, 'DevToolsActivePort');
  for (let i = 0; i < 600 && !existsSync(portFile); i++) await sleep(100); // A busy CI machine needs a while.
  const port = readFileSync(portFile, 'utf8').split('\n')[0];
  let page;
  for (let i = 0; i < 50 && !page; i++) {
    const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
    page = targets.find((target) => target.type === 'page' && target.url.startsWith(values.url.split('#')[0]));
    if (!page) await sleep(100);
  }
  if (!page) throw new Error(`Cannot open ${values.url}. Is the dev server running?`);

  const socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve) => socket.addEventListener('open', resolve, { once: true }));
  let id = 0;
  const evaluate = (expression) =>
    new Promise((resolve, reject) => {
      const current = ++id;
      socket.addEventListener('message', function listen({ data }) {
        const message = JSON.parse(data);
        if (message.id !== current) return;
        socket.removeEventListener('message', listen);
        if (message.error) reject(new Error(message.error.message));
        else resolve(message.result.result.value);
      });
      const params = { expression, awaitPromise: true, returnByValue: true };
      socket.send(JSON.stringify({ id: current, method: 'Runtime.evaluate', params }));
    });

  for (let i = 0; !(await evaluate('Boolean(window.runBenchmark)')); i++) {
    if (i === 100) throw new Error('The benchmark page did not load');
    await sleep(200);
  }
  const report = await evaluate('window.runBenchmark().then((r) => r, (e) => "Error: " + e.message)');
  if (!report || report.startsWith('Error')) throw new Error(report || 'No result');
  console.log(report);
  if (values.out) writeFileSync(values.out, `${report}\n`);
  // Closing through the browser also stops its GPU and renderer processes.
  socket.send(JSON.stringify({ id: ++id, method: 'Browser.close' }));
  await Promise.race([new Promise((resolve) => browser.once('exit', resolve)), sleep(5000)]);
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  browser.kill();
  await sleep(500);
  try {
    rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 300 });
  } catch {
    console.error(`Could not remove the temporary profile ${profile}`);
  }
}
