import { chromium } from '/opt/npm-tools/node_modules/playwright/index.mjs';
import http from 'http'; import fs from 'fs'; import path from 'path';
const [glb, outdir, viewsFile, W, H, FOV] = process.argv.slice(2);
const types = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.glb': 'model/gltf-binary' };
const srv = http.createServer((q, r) => { const f = path.join('/tmp/kweb', decodeURIComponent(q.url.split('?')[0])); if (!fs.existsSync(f)) { r.writeHead(404); r.end(); return; } r.writeHead(200, { 'Content-Type': types[path.extname(f)] || 'application/octet-stream' }); fs.createReadStream(f).pipe(r); }).listen(8766);
const b = await chromium.launch({ executablePath: '/usr/bin/google-chrome', args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: +W, height: +H } }); p.on('console', m => console.log('console:', m.text().slice(0, 200))); p.on('pageerror', e => console.log('err', e.message));
await p.goto(`http://localhost:8766/r.html?glb=${glb}&w=${W}&h=${H}&fov=${FOV}`); await p.waitForFunction(() => window.READY, null, { timeout: 300000 });
const views = JSON.parse(fs.readFileSync(viewsFile));
for (const v of views) { const d = await p.evaluate(a => window.shot(a.eye, a.yaw, a.pitch, a.mode, a.fov), v); fs.writeFileSync(path.join(outdir, v.name + '.png'), Buffer.from(d.split(',')[1], 'base64')); console.log('shot', v.name); }
await b.close(); srv.close();
