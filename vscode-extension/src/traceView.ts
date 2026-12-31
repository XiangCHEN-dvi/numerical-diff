import type { Difference, FunctionRanges, Metrics, Sample, Step } from "./protocol";

export type DisplayPaths = { left: string; right: string };

export function renderTraceView(
  samples: Sample[], leftPath: string, rightPath: string,
  leftSource: string, rightSource: string, method: string, equivalent: boolean,
  nonce: string, functionName: string, functionRanges?: FunctionRanges,
  displayPaths?: DisplayPaths, metrics?: Metrics
): string {
  const escape = (s: string) => s.replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]!));
  const sources = [leftSource.split(/\r?\n/), rightSource.split(/\r?\n/)];
  const basename = (name: string) => name.split(/[\\/]/).pop() ?? name;
  const title = `${basename(leftPath)} ↔ ${basename(rightPath)} · ${functionName}`;
  const fileHeading = (file: string, displayedPath: string, side: string) => `<div class="file-heading" aria-label="${side} file" title="${escape(file)}"><div class="file-name"><strong>${escape(basename(file))}</strong><span>${escape(displayedPath)}</span></div></div>`;
  const differenceText = (d: Difference) =>
    `Largest difference at [${d.index.join(", ")}] · ${d.left} vs ${d.right}`;
  const cell = (step: Step | null, side: number, status: string) => step
    ? `<div class="cell ${status}"><details class="tensor"><summary class="code" title="Expand numerical value"><span class="line">${step.line}</span><code>${escape(sources[side][step.line - 1] ?? "")}</code></summary><div class="value">${escape(step.kind)} · ${escape(step.dtype)} [${step.shape.join(", ")}] <code>${escape(step.value)}</code>${step.difference ? `<div>${escape(differenceText(step.difference))} · |Δ| ${escape(String(step.difference.max_abs_error))}</div>` : ""}</div></details></div>`
    : '<div class="cell empty" aria-label="No aligned step"></div>';
  const result = `<div class="result-summary">
    <strong>Original outputs ${equivalent ? "match" : "differ"}</strong>
    ${metrics ? `<span>Selected traces ${metrics.trace_equivalent ? "match" : "differ"}</span>
    <span>Samples checked ${escape(String(metrics.samples_checked))}</span>
    ${metrics.output_max_abs_error !== undefined ? `<span>Max output error (abs / rel) ${escape(String(metrics.output_max_abs_error))} / ${escape(String(metrics.output_max_rel_error))}</span>` : ""}
    <span>Max trace error (abs / rel) ${escape(String(metrics.max_abs_error))} / ${escape(String(metrics.max_rel_error))}</span>` : ""}
  </div>`;
  const panels = samples.map((sample, index) => {
    const injection = sample.intervention;
    const original = sample.original_outputs;
    const worst = original?.largest_difference;
    const summary = original ? [
      `Original outputs ${original.equivalent ? "match" : "differ"} · Left ${original.left} · Right ${original.right}`,
      `Error (abs / rel) ${original.max_abs_error} / ${original.max_rel_error}`,
      worst?.index.length ? differenceText(worst) : "",
    ].filter(Boolean).join(" · ") : "";
    const failures = sample.search?.failed
      ? `${sample.search.failed} of ${sample.search.attempted} interventions failed. ${sample.search.first_failure ?? ""}` : "";
    const note = injection
      ? `Intervention: ${injection.side} line ${injection.target_line} uses the opposite side's line ${injection.donor_line}. ` +
        (injection.injected_value !== undefined
          ? `Donor (${injection.donor_dtype}) ${injection.donor_value} → Injected (${injection.injected_dtype}) ${injection.injected_value}. ` : "") +
        `Matches below are evaluated under this intervention.`
      : "";
    let rows = "";
    let rowIndex = 0;
    const ranges = functionRanges ? [functionRanges.left, functionRanges.right]
      : sources.map(lines => ({ start: 1, end: lines.length }));
    const cursors = ranges.map(range => range.start);
    const contextCell = (line: number | undefined, side: number) => line === undefined
      ? '<div class="cell empty"></div>'
      : `<div class="cell context"><div class="code"><span class="line">${line}</span><code>${escape(sources[side][line - 1] ?? "")}</code></div></div>`;
    const addContext = (leftEnd: number, rightEnd: number) => {
      const pending = [leftEnd, rightEnd].map((end, side) => {
        const lines: number[] = [];
        while (cursors[side] < end && cursors[side] <= ranges[side].end) lines.push(cursors[side]++);
        return lines;
      });
      for (let j = 0; j < Math.max(pending[0].length, pending[1].length); j++) {
        rows += `<div class="row context">${contextCell(pending[0][j], 0)}${contextCell(pending[1][j], 1)}</div>`;
      }
    };
    const addEvent = (left: Step | null, right: Step | null, match: boolean) => {
      addContext(left?.line ?? cursors[0], right?.line ?? cursors[1]);
      rows += `<div class="row${match ? "" : " difference"}" data-row="${rowIndex++}">${cell(left, 0, match ? "match" : "removed")}${cell(right, 1, match ? "match" : "added")}</div>`;
      if (left) cursors[0] = Math.max(cursors[0], left.line + 1);
      if (right) cursors[1] = Math.max(cursors[1], right.line + 1);
    };
    for (let i = 0; i < sample.alignment.length;) {
      const op = sample.alignment[i];
      if (op.tag === "match") {
        addEvent(op.left, op.right, true);
        i++;
      } else {
        const left: Step[] = [], right: Step[] = [];
        while (i < sample.alignment.length && sample.alignment[i].tag !== "match") {
          const gap = sample.alignment[i++];
          if (gap.left) left.push(gap.left);
          if (gap.right) right.push(gap.right);
        }
        // Adjacent unmatched events share display rows, not semantic pairing.
        for (let j = 0; j < Math.max(left.length, right.length); j++) {
          addEvent(left[j] ?? null, right[j] ?? null, false);
        }
      }
    }
    addContext(ranges[0].end + 1, ranges[1].end + 1);
    return `<section data-sample="${index}" ${index ? "hidden" : ""}>${[summary, failures, note].filter(Boolean).map(text => `<div class="note">${escape(text)}</div>`).join("")}${rows}</section>`;
  }).join("");
  return `<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><title>${escape(title)}</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'nonce-${nonce}'; script-src 'nonce-${nonce}';">
<style nonce="${nonce}">
*{box-sizing:border-box}body{margin:0;color:var(--vscode-editor-foreground,#ddd);background:var(--vscode-editor-background,#202020);font:13px var(--vscode-font-family, sans-serif)}
header{position:sticky;top:0;z-index:2;background:var(--vscode-editor-background,#202020);border-bottom:1px solid var(--vscode-panel-border,#555)}
.toolbar{display:flex;align-items:center;gap:12px;padding:12px;flex-wrap:wrap}strong{font-size:14px}select,button{background:var(--vscode-input-background,#333);color:inherit;border:1px solid var(--vscode-input-border,#777);padding:5px;border-radius:3px}button{width:30px;height:30px;cursor:pointer}button:disabled{opacity:.4;cursor:default}button:focus-visible,select:focus-visible{outline:2px solid var(--vscode-focusBorder,#75beff)}
.paths,.row{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.paths>div{padding:10px 12px;overflow-wrap:anywhere;border-top:1px solid var(--vscode-panel-border,#555)}.paths>div+div,.cell+.cell{border-left:1px solid var(--vscode-panel-border,#555)}
.cell{min-width:0;padding:7px 0;border-bottom:1px solid var(--vscode-panel-border,#444)}.code{display:flex;align-items:baseline;min-width:0}.line{flex:0 0 45px;text-align:right;padding-right:10px;color:var(--vscode-editorLineNumber-foreground,#aaa);font:12px monospace}code{font-family:var(--vscode-editor-font-family,monospace);white-space:pre-wrap;overflow-wrap:anywhere;min-width:0}.code>code{padding-right:8px}.value{padding:6px 12px 0 45px;font-size:11px;overflow-wrap:anywhere;opacity:.85}.value code{display:block;margin-top:3px}.removed{background:var(--vscode-diffEditor-removedTextBackground,#642c2c);border-left:3px solid #d86b6b}.added{background:var(--vscode-diffEditor-insertedTextBackground,#234d32);border-left:3px solid #62ad79}.empty{background:var(--vscode-editorGutter-background,#252525)}.note{padding:10px 12px;border-bottom:1px solid var(--vscode-panel-border,#555);color:var(--vscode-descriptionForeground,#bbb)}.row{scroll-margin-top:160px}.row.current{outline:2px solid var(--vscode-focusBorder,#75beff);outline-offset:-2px}details{margin:16px 12px}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:12px}.legend{font-size:12px}.red{color:#e88a8a}.green{color:#85c99a}
.tensor{margin:0}.tensor>summary{list-style:none}.tensor>summary::-webkit-details-marker{display:none}.tensor>summary::before{content:'\u25b8';flex:0 0 14px;text-align:center}.tensor[open]>summary::before{content:'\u25be'}.tensor>summary:focus-visible{outline:2px solid var(--vscode-focusBorder,#75beff)}
.context .code{padding-left:14px}
:root{--border:var(--vscode-widget-border,rgba(128,128,128,.22));--muted:var(--vscode-descriptionForeground,#969696);--surface:var(--vscode-sideBar-background,#252526)}
body{font-size:12px;letter-spacing:0;line-height:1.5}header{border-color:var(--border)}
.toolbar{min-height:48px;padding:8px 16px;gap:10px 16px;border-bottom:1px solid var(--border)}
.method{color:var(--muted);font-size:11px;font-family:var(--vscode-editor-font-family,monospace);overflow-wrap:anywhere}
.result{display:inline-flex;align-items:center;gap:7px;font-size:11px}.result::before{content:'';width:6px;height:6px;flex-shrink:0;border-radius:50%;background:var(--vscode-charts-orange,#d69c54)}.result.equal::before{background:var(--vscode-testing-iconPassed,#73b991)}
.controls{display:flex;align-items:center;gap:6px;margin-left:auto;flex-wrap:wrap}.controls label{display:flex;align-items:center;gap:8px;color:var(--muted);margin-right:8px}select{height:28px;min-width:55px;background:var(--vscode-dropdown-background,#303031);border-color:var(--border);font:inherit;padding:2px 8px}
button{border:0;background:transparent;width:28px;height:28px;font-size:17px;padding:0;color:var(--muted)}button:hover:not(:disabled){background:var(--vscode-toolbar-hoverBackground,rgba(128,128,128,.18));color:var(--vscode-editor-foreground,#ddd)}
#count{color:var(--muted);min-width:130px;font-size:11px;font-variant-numeric:tabular-nums}.legend{display:flex;gap:12px;font-size:10px;color:var(--muted)}.legend span{display:flex;align-items:center;gap:5px;color:inherit}.legend span::before{content:'';width:7px;height:7px;border-radius:1px}.legend .red::before{background:#cf7272}.legend .green::before{background:#6eaa80}
.paths{background:var(--surface)}.paths>.file-heading{display:flex;align-items:center;gap:12px;padding:12px 18px;min-width:0;border-top:0}.paths>div+div,.cell+.cell{border-left:1px solid var(--border)}.side-label{font-size:10px;color:var(--muted);text-transform:uppercase;flex-shrink:0}.file-name{min-width:0}.file-name strong{display:block;font-size:12px;font-weight:600}.file-name>span{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--muted);font-size:10px;margin-top:2px}
.note{overflow-wrap:anywhere;padding:9px 18px;font-size:11px;color:var(--muted);border-color:var(--border);line-height:1.6}.cell{border-bottom:0;padding:2px 0;min-height:26px;border-left:3px solid transparent}.cell+.cell{border-left:1px solid var(--border)}.code{line-height:22px;font-size:13px;min-height:22px}.line{flex-basis:44px;font-size:11px;line-height:22px;user-select:none;opacity:.65}.code>code{padding-right:16px;tab-size:4}.tensor>summary::before{color:var(--muted);opacity:.6}.tensor>summary:hover::before{opacity:1}.row:hover .line{opacity:1}
.removed{background:var(--vscode-diffEditor-removedLineBackground,rgba(210,80,80,.13));box-shadow:inset 3px 0 #c76969;border-left-color:transparent}.added{background:var(--vscode-diffEditor-insertedLineBackground,rgba(74,160,95,.13));box-shadow:inset 3px 0 #68a77a}.empty{background:var(--vscode-editorGutter-background,rgba(128,128,128,.04))}.row.current{outline-width:1px;outline-offset:-1px}
.value{margin:6px 14px 8px 58px;padding:10px 12px;border-left:2px solid var(--border);background:var(--vscode-textCodeBlock-background,rgba(128,128,128,.08));color:var(--muted);opacity:1;font-size:10px}.value code{font-size:12px;color:var(--vscode-editor-foreground,#ddd);line-height:1.65;margin-top:6px}section{padding-bottom:20px}
.toolbar,.method,.result,#count,.legend,.side-label,.file-name strong,.note{font-size:13px}
@media(max-width:650px){.toolbar{padding:8px 10px;gap:6px 12px}.controls{margin-left:0;width:100%}.legend{margin-left:auto}.paths>.file-heading{padding:10px;gap:8px}.side-label{display:none}.line{flex-basis:30px}.code>code{padding-right:6px}.value{margin-left:12px}.note{padding:8px 10px}#count{min-width:100px}}
.toolbar .legend{margin-left:auto}.sample-toolbar .controls{margin-left:0}.sample-toolbar{min-height:42px}
:root{--comparison-font-size:var(--vscode-editor-font-size,14px)}
.toolbar,.method,.controls,.controls label,.controls select,#count,.legend,.file-name strong,.note,.code,.code>code{font-size:var(--comparison-font-size)}
.toolbar{font-family:var(--vscode-editor-font-family,monospace)}.method,.controls label,#count,.legend{color:var(--vscode-editor-foreground,#ddd)}
.controls select{height:32px;min-width:64px}.controls button{width:32px;height:32px}
:root{--line-gutter:30px;--fold-gutter:28px}
.code,.context .code{display:grid;grid-template-columns:var(--fold-gutter) var(--line-gutter) minmax(0,1fr);align-items:baseline;padding-left:0;min-height:28px;line-height:28px}
.paths>.file-heading{padding-left:calc(var(--line-gutter) + var(--fold-gutter) + 3px)}
.paths>.file-heading+.file-heading{padding-left:calc(var(--line-gutter) + var(--fold-gutter))}
.code>.line{grid-column:2;grid-row:1;padding-left:2px;padding-right:0;font-size:12px;line-height:28px;text-align:left}
.code>code{grid-column:3;grid-row:1;line-height:28px}
.tensor>summary::before{grid-column:1;grid-row:1;align-self:start;display:block;width:26px;height:28px;line-height:28px;font-size:22px;opacity:1;color:var(--vscode-editor-foreground,#ddd);border-radius:3px}
.tensor>summary:hover::before{background:var(--vscode-toolbar-hoverBackground,rgba(128,128,128,.18))}
.value{margin-left:calc(var(--line-gutter) + var(--fold-gutter))}
:root{--toolbar-font-size:calc(var(--comparison-font-size) + 1px)}
.toolbar,.toolbar .controls,.toolbar .controls label,.toolbar select,.toolbar .method,.toolbar .legend,.toolbar #count{font-size:var(--toolbar-font-size)}
.toolbar{flex-wrap:nowrap;overflow-x:auto}.toolbar>.controls{margin-left:0;width:auto;flex-wrap:nowrap;flex-shrink:0}.toolbar>.method,.toolbar>.legend{white-space:nowrap;flex-shrink:0;border-left:1px solid var(--border);padding-left:16px}.toolbar>.method{margin-left:auto;text-align:right}.toolbar>.legend{margin-left:0}
.result-summary{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 20px;padding:8px 12px;border-bottom:1px solid var(--vscode-panel-border,#555)}
</style></head><body><header>${result}<div class="toolbar"><div class="controls"><label>Sample <select id="sample">${samples.map((s, i) => `<option value="${i}">${s.index}</option>`).join("")}</select></label><button id="prev" title="Previous difference" aria-label="Previous difference">&#8593;</button><button id="next" title="Next difference" aria-label="Next difference">&#8595;</button><span id="count" aria-live="polite"></span></div><span class="method">Diff Algorithm: ${escape(method)}</span><span class="legend"><span class="red">Left unmatched</span><span class="green">Right unmatched</span></span></div><div class="paths">${fileHeading(leftPath, displayPaths?.left ?? leftPath, "Left")}${fileHeading(rightPath, displayPaths?.right ?? rightPath, "Right")}</div></header>
<main>${panels}</main>
<script nonce="${nonce}">
const sections=[...document.querySelectorAll('section')];let differences=[],position=-1;
document.querySelectorAll('.tensor').forEach(detail=>detail.addEventListener('toggle',()=>{
  detail.closest('.row').querySelectorAll('.tensor').forEach(peer=>{if(peer.open!==detail.open)peer.open=detail.open;});
}));
function update(){differences=[...sections.find(s=>!s.hidden).querySelectorAll('.difference')];position=-1;document.getElementById('count').textContent=differences.length+' difference rows';for(const id of ['prev','next'])document.getElementById(id).disabled=!differences.length;document.querySelectorAll('.current').forEach(r=>r.classList.remove('current'));}
document.getElementById('sample').addEventListener('change',e=>{sections.forEach((s,i)=>s.hidden=i!==Number(e.target.value));update();window.scrollTo(0,0);});
function move(delta){if(!differences.length)return;differences.forEach(r=>r.classList.remove('current'));position=position<0?(delta>0?0:differences.length-1):(position+delta+differences.length)%differences.length;differences[position].classList.add('current');differences[position].scrollIntoView({block:'center'});document.getElementById('count').textContent=(position+1)+' / '+differences.length+' difference rows';}
document.getElementById('prev').onclick=()=>move(-1);document.getElementById('next').onclick=()=>move(1);if(sections.length)update();
</script></body></html>`;
}
