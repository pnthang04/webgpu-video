import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { defineConfig } from 'vite';

const models = resolve(import.meta.dirname, 'public/models');

// `npm run build:extension` writes a folder that Chrome can load as an unpacked extension.
export default defineConfig({
  publicDir: 'extension',
  build: {
    target: 'es2022',
    outDir: 'dist-extension',
    // A content script must be one plain file.
    lib: { entry: resolve(import.meta.dirname, 'src/extension.ts'), formats: ['iife'], name: 'upscaler', fileName: () => 'content.js' },
  },
  plugins: [
    {
      name: 'copy-live-model',
      generateBundle() {
        const registry = readFileSync(`${models}/registry.json`, 'utf8');
        const { live } = JSON.parse(registry) as { live: string };
        for (const name of ['registry.json', `${live}.json`, `${live}.bin`]) {
          this.emitFile({ type: 'asset', fileName: `models/${name}`, source: readFileSync(`${models}/${name}`) });
        }
      },
    },
  ],
});
