const { test } = require('node:test');
const assert = require('node:assert/strict');
const { renderTraceView } = require('../dist/traceView');

test('renders numerical gaps, matches, provenance and escaped source', () => {
  const step = { line: 1, kind: 'assignment', shape: [2], dtype: 'float64', value: '[1 2]' };
  const samples = [{ index: 0, intervention: { side: 'right', target_line: 1, donor_line: 1, donor_value: "0.12501", donor_dtype: "float64", injected_value: "0.125", injected_dtype: "float16" }, alignment: [
    { tag: 'left', left: step, right: null },
    { tag: 'right', left: null, right: step },
    { tag: 'match', left: step, right: step }
  ] }];
  const html = renderTraceView(samples, 'left.py', 'right.py', '</script><img src=x>', 'renamed = x', 'brute_force_intervention', false, 'testnonce', 'kernel');
  assert.ok(html.includes('<title>left.py ↔ right.py · kernel</title>'));
  assert.equal((html.match(/<details class="tensor">/g) || []).length, 4);
  assert.ok(!html.includes('<details class="tensor" open'));
  assert.equal((html.match(/class="row difference"/g) || []).length, 1);
  assert.equal((html.match(/class="cell match"/g) || []).length, 2);
  assert.ok(html.includes('cell removed') && html.includes('cell added'));
  assert.ok(html.includes('Intervention: right line 1'));
  assert.ok(html.includes('Donor (float64) 0.12501 → Injected (float16) 0.125'));
  assert.ok(html.includes('Original outputs differ'));
  assert.equal((html.match(/class="toolbar"/g) || []).length, 1);
  assert.ok(html.includes('Diff Algorithm: brute_force_intervention'));
  assert.ok(html.indexOf('<label>Sample') < html.indexOf('Diff Algorithm:'));
  assert.ok(html.includes('&lt;/script&gt;&lt;img src=x&gt;'));
  assert.ok(!html.includes('<img src=x>'));
  assert.ok(!html.includes('Full source snapshots'));
});

test('renders complete function context without neighboring functions', () => {
  const source = 'import numpy\n\ndef kernel(x):\n    # retained comment\n    y = (\n        x + 1\n    )\n    if False:\n        unused = 9\n    return y\n\ndef unrelated():\n    pass';
  const step = line => ({ line, kind: line === 10 ? 'return' : 'assignment', shape: [], dtype: 'int64', value: '2' });
  const samples = [{index:0,intervention:null,alignment:[5,10].map(line=>({tag:'match',left:step(line),right:step(line)}))}];
  const html = renderTraceView(samples,'l.py','r.py',source,source,'lcs',true,'nonce','kernel', {left:{start:3,end:10},right:{start:3,end:10}});
  for (const text of ['def kernel(x):','# retained comment','x + 1','unused = 9','return y']) assert.ok(html.includes(text));
  assert.ok(!html.includes('import numpy'));
  assert.ok(!html.includes('def unrelated'));
  assert.equal((html.match(/class="cell context"/g)||[]).length,12);
});

test('expansion and collapse synchronize only the same alignment row', () => {
  const vm = require('node:vm');
  const listeners = [];
  const pair = [{open:false}, {open:false}];
  const unrelated = {open:false};
  for (const detail of [...pair,unrelated]) {
    detail.addEventListener = (event, handler) => listeners.push(handler);
    detail.closest = () => ({querySelectorAll:()=>detail===unrelated?[unrelated]:pair});
  }
  const controls = {sample:{addEventListener(){}},prev:{},next:{}};
  const document = {
    querySelectorAll: selector => selector === '.tensor' ? [...pair,unrelated] : [],
    getElementById: id => controls[id]
  };
  const html = renderTraceView([],'l','r','','','lcs',true,'nonce','kernel');
  const script = html.match(/<script nonce="nonce">([\s\S]*?)<\/script>/)[1];
  vm.runInNewContext(script,{document});
  pair[0].open=true; listeners[0](); listeners[1]();
  assert.ok(pair.every(detail=>detail.open));
  assert.equal(unrelated.open,false);
  pair[1].open=false; listeners[1](); listeners[0]();
  assert.ok(pair.every(detail=>!detail.open));
});

test('file headings display workspace-relative paths and retain absolute tooltips', () => {
  const html = renderTraceView([], '/workspace/src/left.py', '/workspace/lib/right.cpp',
    '', '', 'lcs', true, 'nonce', 'kernel', undefined,
    {left: 'src/left.py', right: 'lib/right.cpp'});
  assert.match(html, /<span>src\/left\.py<\/span>/);
  assert.match(html, /<span>lib\/right\.cpp<\/span>/);
  assert.match(html, /title="\/workspace\/src\/left\.py"/);
});

test('original outputs and selected alignment have separate summaries', () => {
  const html = renderTraceView([], 'l', 'r', '', '', 'lcs', true, 'nonce', 'kernel',
    undefined, undefined, {trace_equivalent:false, samples_checked:2, max_abs_error:'inf', max_rel_error:1});
  assert.match(html, /Original outputs match/);
  assert.match(html, /Selected traces differ/);
  assert.match(html, /Samples checked 2/);
  assert.match(html, /inf \/ 1/);
});

test('original previews and array differences are escaped and kept per sample', () => {
  const html = renderTraceView([{index:0, alignment:[], intervention:null,
    original_outputs:{left:'<x>',right:'[4]',equivalent:false,max_abs_error:2,max_rel_error:0.5,
      largest_difference:{index:[7],left:'2',right:'4'}},
    search:{failed:1,attempted:2,first_failure:'<failure>'}}],
    'l','r','','','lcs',false,'nonce','kernel');
  assert.match(html, /Left &lt;x&gt; · Right \[4\]/);
  assert.match(html, /Largest difference at \[7\]/);
  assert.match(html, /1 of 2 interventions failed. &lt;failure&gt;/);
});
