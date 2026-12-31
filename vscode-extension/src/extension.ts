import * as vscode from "vscode";
import { runComparison } from "./serviceClient";
import type { CompareRequest } from "./protocol";
import * as path from "path";
import { existsSync } from "fs";
import { resolveServiceDirectory } from "./serviceEnvironment";
import { renderTraceView } from "./traceView";
import { createHash, randomBytes } from "crypto";

// VS Code registers these defaults from the packaged manifest.
const manifest = require("../package.json");
const settings = manifest.contributes.configuration.properties;
const setting = (key: string) => settings["numericalDiff." + key];

export function activate(context: vscode.ExtensionContext) {
  const disposable = vscode.commands.registerCommand(
    "numericalDiff.compareWithService",
    async () => {
      if (!vscode.workspace.isTrusted) {
        vscode.window.showErrorMessage(
          "Numerical Diff is disabled in untrusted workspaces because comparing files executes their code."
        );
        return;
      }
      const editorPaths = getComparisonFiles();
      if (!editorPaths) {
        vscode.window.showErrorMessage(
          "Show exactly two different files in visible editors, or keep exactly two different files open in tabs, then run Numerical Diff again."
        );
        return;
      }
      const [leftPath, rightPath] = editorPaths;
      const functionName = await vscode.window.showInputBox({
        prompt: "Function name in both files",
        value: "kernel",
      });
      if (!functionName) {
        return;
      }

      const resource = vscode.Uri.file(leftPath);
      const config = vscode.workspace.getConfiguration("numericalDiff", resource);
      const get = <T>(key: string): T => config.get<T>(key, setting(key).default);
      const method = get<string>("method");
      if (!setting("method").enum.includes(method)) {
        vscode.window.showErrorMessage(`Unsupported Numerical Diff method: ${method}`);
        return;
      }

      const crossLanguage = [leftPath, rightPath].some(p => path.extname(p).toLowerCase() !== ".py");
      const configuredShape = get<number[]>("inputShape");
      let inputShape = configuredShape;
      if (crossLanguage) {
        const shapeText = await vscode.window.showInputBox({
          prompt: "Input shape as JSON: [] for scalar, [n] for vector, [rows, columns] for matrix",
          value: "[]",
          validateInput: text => {
            try {
              const shape = JSON.parse(text);
              if (Array.isArray(shape) && shape.length <= 2 &&
                  shape.every(n => Number.isSafeInteger(n) && n > 0)) return undefined;
            } catch { /* Validation message below. */ }
            return "Enter [], [positive integer], or [positive integer, positive integer].";
          },
        });
        if (shapeText === undefined) return;
        inputShape = JSON.parse(shapeText);
      }

      const defaultNumSamples = manifest.sampleDefaults[crossLanguage ? "external" : "python"];
      const configuredNumSamples = config.get<number>("numSamples");
      const numSamples = Number.isSafeInteger(configuredNumSamples) && configuredNumSamples! > 0
        ? configuredNumSamples!
        : defaultNumSamples;
      if (configuredNumSamples !== undefined && configuredNumSamples !== numSamples) {
        vscode.window.showWarningMessage(
          `Ignoring invalid numericalDiff.numSamples value ${String(configuredNumSamples)}; using ${numSamples}.`
        );
      }
      const configuredTimeout = get<number>("timeoutSeconds");
      const timeoutSeconds = Number.isFinite(configuredTimeout) && configuredTimeout >= setting("timeoutSeconds").minimum &&
        configuredTimeout <= setting("timeoutSeconds").maximum
        ? configuredTimeout
        : setting("timeoutSeconds").default;
      if (configuredTimeout !== timeoutSeconds) {
        vscode.window.showWarningMessage(
          `Ignoring invalid numericalDiff.timeoutSeconds value ${String(configuredTimeout)}; using ${timeoutSeconds}.`
        );
      }

      const rtol = get<number>("rtol");
      const atol = get<number>("atol");
      const seed = get<number>("seed");
      if (![rtol, atol].every(v => Number.isFinite(v) && v >= 0) ||
          !Number.isSafeInteger(seed) || seed < 0) {
        vscode.window.showErrorMessage("Use finite non-negative tolerances and a non-negative safe integer seed.");
        return;
      }
      const req: CompareRequest = {
        left_path: leftPath,
        right_path: rightPath,
        function_name: functionName,
        num_samples: numSamples,
        input_shape: inputShape,
        rtol, atol, seed,
        method,
        timeout_seconds: timeoutSeconds,
      };

      const moduleName = get<string>("serviceModule");
      const serviceCwdConfig = get<string>("serviceWorkingDirectory");

      const workspaceRoot = vscode.workspace.getWorkspaceFolder(resource)?.uri.fsPath
        ?? vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
      if (!workspaceRoot) {
        vscode.window.showErrorMessage("Open a workspace folder first.");
        return;
      }
      const cwd = resolveServiceDirectory(
        serviceCwdConfig,
        workspaceRoot,
        context.extensionMode === vscode.ExtensionMode.Development ? context.extensionPath : undefined
      );
      const configuredPython = get<string>("servicePythonPath").trim();
      const localPython = path.join(cwd, ".venv", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
      const pyExec = configuredPython || (existsSync(localPython)
        ? localPython
        : process.platform === "win32" ? "python" : "python3");

      try {
        const documents = await Promise.all(editorPaths.map(p => vscode.workspace.openTextDocument(p)));
        if (documents.some(d => d.isDirty)) {
          const save = await vscode.window.showWarningMessage(
            "Save changes to the selected files before comparing?", { modal: true }, "Save and Compare"
          );
          if (!save) return;
          for (const document of documents) {
            if (document.isDirty && !await document.save()) {
              vscode.window.showErrorMessage("Save both files before comparing.");
              return;
            }
          }
        }
        const versions = documents.map(d => d.version);
        const [leftSource, rightSource] = documents.map(d => d.getText());
        const verifyEditors = () => {
          if (documents.some((d, i) => d.isDirty || d.isClosed || d.version !== versions[i])) {
            throw new Error("A compared document changed. Run the comparison again.");
          }
        };
        const hashes = await Promise.all(documents.map(async (doc, i) => {
          const bytes = await vscode.workspace.fs.readFile(doc.uri);
          if (Buffer.from(bytes).toString("utf8").replace(/^\uFEFF/, "").replace(/\r\n/g, "\n")
              !== [leftSource, rightSource][i].replace(/\r\n/g, "\n")) {
            throw new Error("Editor and disk contents differ. Save both files as UTF-8 and retry.");
          }
          return createHash("sha256").update(bytes).digest("hex");
        }));
        req.source_sha256 = { left: hashes[0], right: hashes[1] };
        verifyEditors();
        const response = await vscode.window.withProgress(
          { location: vscode.ProgressLocation.Notification, title: `Numerical Diff: ${method}` },
          () => runComparison(pyExec, moduleName, req, cwd, timeoutSeconds + 5)
        );
        if (response.status === "error" || !response.result) {
          vscode.window.showErrorMessage(
            `Numerical Diff failed: ${response.message ?? "unknown error"}`
          );
          return;
        }

        verifyEditors();
        const r = response.result;
        if (!r.samples?.length) {
          throw new Error("The service did not return trace alignments. Use the updated numerical_diff service.");
        }
        const panel = vscode.window.createWebviewPanel(
          "numericalDiff.trace", `${path.basename(leftPath)} ↔ ${path.basename(rightPath)} · ${functionName}`, vscode.ViewColumn.Active,
          { enableScripts: true, localResourceRoots: [] }
        );
        const relativePath = (file: string) => {
          const relative = path.relative(workspaceRoot, file) || path.basename(file);
          return relative.split(path.sep).join("/");
        };
        panel.webview.html = renderTraceView(r.samples, leftPath, rightPath,
          leftSource, rightSource, method, r.equivalent, randomBytes(16).toString("hex"), functionName,
          r.function_ranges, { left: relativePath(leftPath), right: relativePath(rightPath) }, r);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        vscode.window.showErrorMessage(`Numerical Diff failed: ${message}`);
      }
    }
  );

  context.subscriptions.push(disposable);
}

export function deactivate() {}

function getComparisonFiles(): [string, string] | null {
  const fileEditors = vscode.window.visibleTextEditors
    .filter((editor) => editor.document.uri.scheme === "file")
    .sort((a, b) => (a.viewColumn ?? 0) - (b.viewColumn ?? 0));

  const uniquePaths: string[] = [];
  for (const editor of fileEditors) {
    const p = editor.document.uri.fsPath;
    if (!uniquePaths.includes(p)) {
      uniquePaths.push(p);
    }
  }

  if (uniquePaths.length === 2) {
    return [uniquePaths[0], uniquePaths[1]];
  }

  const openPaths = new Set<string>();
  const groups = [...vscode.window.tabGroups.all].sort((a, b) => a.viewColumn - b.viewColumn);
  for (const group of groups) {
    for (const tab of group.tabs) {
      if (tab.input instanceof vscode.TabInputText && tab.input.uri.scheme === "file") {
        openPaths.add(tab.input.uri.fsPath);
      }
    }
  }
  const paths = [...openPaths];
  return paths.length === 2 ? [paths[0], paths[1]] : null;
}
