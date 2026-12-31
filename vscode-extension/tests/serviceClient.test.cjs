const { test } = require('node:test');
const assert = require('node:assert/strict');
const { runComparison } = require('../dist/serviceClient');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

test('invalid service JSON rejects promptly', { timeout: 5000 }, async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nd-client-'));
  t.after(() => fs.rmSync(dir, {recursive:true, force:true}));
  const script = path.join(dir, 'service.cjs');
  fs.writeFileSync(script, "process.stdin.resume(); process.stdin.on('end', () => console.log('bad json'));");
  await assert.rejects(runComparison(process.execPath, 'unused', {}, dir, 30, [script]), /invalid JSON response/);
});

test('cancelling the command does not save dirty editors', async t => {
  const Module = require('node:module');
  const original = Module._load;
  let command, saves = 0, prompts = 0;
  const editors = ['left.py', 'right.c'].map((file, i) => ({
    document: { uri: { scheme: 'file', fsPath: file } }, viewColumn: i + 1
  }));
  const vscode = {
    commands: { registerCommand: (_, callback) => { command = callback; } },
    Uri: { file: p => p }, ExtensionMode: { Development: 2 },
    workspace: {
      isTrusted: true, getWorkspaceFolder: () => ({ uri: { fsPath: process.cwd() } }),
      getConfiguration: () => ({ get: (_, fallback) => fallback }),
      openTextDocument: async () => ({ isDirty: true, save: () => { saves++; return true; } })
    },
    window: { visibleTextEditors: editors, showWarningMessage: async () => { prompts++; } }
  };
  Module._load = function (name, ...args) {
    return name === 'vscode' ? vscode : original.call(this, name, ...args);
  };
  try {
    require('../dist/extension').activate({ subscriptions: [] });
  } finally {
    Module._load = original;
  }
  for (const answers of [[], ['kernel'], ['kernel', '[]']]) {
    vscode.window.showInputBox = async () => answers.shift();
    await command();
  }
  assert.equal(prompts, 1);
  assert.equal(saves, 0);
});

for (const [rightFile, configured, expected] of [
  ['b.py', undefined, 20], ['b.cpp', undefined, 1], ['b.cpp', 7, 7], ['b.py', 5, 5],
]) {
  test(`sample count and stale source check for ${rightFile} (setting ${configured})`, async t => {
    const Module = require('node:module');
    const original = Module._load;
    const entry = require.resolve('../dist/extension');
    delete require.cache[entry];
    t.after(() => { delete require.cache[entry]; });
    let command, displayed = 0, message = '', calls = 0;
    const documents = ['a.py', rightFile].map(file => ({
      uri: { scheme: 'file', fsPath: file }, version: 1, getText: () => 'return 1'
    }));
    const vscode = {
      commands: { registerCommand: (_, callback) => { command = callback; } },
      Uri: { file: p => p }, ExtensionMode: { Development: 2 },
      ProgressLocation: { Notification: 1 }, ViewColumn: { Active: 1 },
      workspace: {
        isTrusted: true, getWorkspaceFolder: () => ({ uri: { fsPath: process.cwd() } }),
        getConfiguration: () => ({ get: (key, fallback) => key === "numSamples" ? configured : fallback }),
        openTextDocument: async p => documents.find(doc => doc.uri.fsPath === p),
        fs: { readFile: async () => Buffer.from('return 1') }
      },
      window: {
        visibleTextEditors: documents.map((document, viewColumn) => ({document, viewColumn})),
        showInputBox: async options => options.value === '[]' ? '[]' : 'kernel', showErrorMessage: m => { message = m; },
        withProgress: (_, run) => run(),
        createWebviewPanel: () => { displayed++; }
      }
    };
    const client = { runComparison: async (_, __, req) => {
      calls++;
      assert.equal(req.num_samples, expected);
      assert.deepEqual(req.input_shape, rightFile === 'b.py' ? [8, 8] : []);
      assert.match(req.source_sha256.left, /^[0-9a-f]{64}$/);
      documents[0].version++;
      return {status: 'ok', result: {samples: [{}]}};
    }};
    Module._load = function (name, ...args) {
      if (name === 'vscode') return vscode;
      if (name === './serviceClient') return client;
      return original.call(this, name, ...args);
    };
    try {
      require(entry).activate({subscriptions: []});
    } finally {
      Module._load = original;
    }
    await command();
    assert.match(message, /document changed/);
    vscode.workspace.fs.readFile = async () => Buffer.from('return 2');
    await command();
    assert.match(message, /disk contents differ/);
    assert.equal(calls, 1);
    assert.equal(displayed, 0);
  });
}

test('client timeout stops the service', { timeout: 10000 }, async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nd-timeout-'));
  t.after(() => fs.rmSync(dir, {recursive:true, force:true}));
  const script = path.join(dir, 'slow.cjs');
  fs.writeFileSync(script, "require('fs').writeFileSync('pid',String(process.pid));setTimeout(()=>{},6000)");
  await assert.rejects(runComparison(process.execPath, 'unused', {}, dir, 1, [script]), /timed out/);
  const pid = Number(fs.readFileSync(path.join(dir, 'pid')));
  for (let i = 0; i < 50; i++) {
    try { process.kill(pid, 0); } catch (err) { if (err.code === 'ESRCH') return; throw err; }
    await new Promise(resolve => setTimeout(resolve, 50));
  }
  assert.fail('service still alive');
});

test('live stdio responses satisfy the TypeScript protocol', { timeout: 60000 }, async t => {
  const root = path.resolve(__dirname, '../..');
  const win = process.platform === 'win32';
  const venv = path.join(root, '.venv', win ? 'Scripts/python.exe' : 'bin/python');
  const python = process.env.NUMERICAL_DIFF_PYTHON ||
    (fs.existsSync(venv) ? venv : win ? 'python' : 'python3');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'nd-protocol-'));
  t.after(() => fs.rmSync(dir, {recursive: true, force: true}));
  const left = path.join(dir, 'left.py'), right = path.join(dir, 'right.py');
  fs.writeFileSync(left, 'def kernel(x):\n    a=x+1\n    return a*2\n');
  const req = {
    left_path: left, right_path: right, function_name: 'kernel', num_samples: 1,
    input_shape: [2], rtol: 0, atol: 0, method: 'brute_force_intervention',
    seed: 0, timeout_seconds: 15
  };
  const fixtures = ['import type { CompareRequest, CompareResponse } from "./protocol";',
    `const request: CompareRequest = ${JSON.stringify(req)};`];
  for (const [i, body] of ['a=x+1\n    return a*2', 'a=x+2\n    return a*2',
                           'return 1', 'raise ValueError("bad input")'].entries()) {
    fs.writeFileSync(right, 'def kernel(x):\n    ' + body + '\n');
    const response = await runComparison(python, 'numerical_diff.server', req, root, 20);
    assert.equal(response.status, i === 3 ? 'error' : 'ok', response.message);
    if (i === 0) assert.equal(response.result.counterexample_sample, null);
    if (i === 1) assert.ok(response.result.samples[0].intervention);
    if (i === 2) assert.equal(response.result.output_max_abs_error, 'inf');
    if (i === 3) assert.match(response.message, /bad input/);
    // Assign via a variable so additional backward-compatible fields are allowed.
    fixtures.push(`const raw${i} = ${JSON.stringify(response)};`,
      `const response${i}: CompareResponse = { ...raw${i}, status: "${response.status}" };`);
  }
  fs.copyFileSync(path.join(root, 'vscode-extension/src/protocol.ts'), path.join(dir, 'protocol.ts'));
  const fixture = path.join(dir, 'contract.ts');
  fs.writeFileSync(fixture, fixtures.join('\n'));
  const ts = require('typescript');
  const program = ts.createProgram([fixture], {strict: true, noEmit: true, types: [], skipLibCheck: true});
  const errors = ts.getPreEmitDiagnostics(program);
  assert.deepEqual(errors.map(e => ts.flattenDiagnosticMessageText(e.messageText, '\n')), []);
});
