import { spawn } from "child_process";
import type { CompareRequest, CompareResponse } from "./protocol";

export function runComparison(
  pythonExec: string,
  moduleName: string,
  req: CompareRequest,
  cwd: string,
  timeoutSeconds: number,
  args = ["-m", moduleName, "--stdio"]
): Promise<CompareResponse> {
  return new Promise((resolve, reject) => {
    const child = spawn(pythonExec, args, { cwd });
    let stdoutBuf = "";
    let stderrBuf = "";
    let settled = false;
    const finish = (action: () => void) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      action();
    };
    const stop = () => {
      if (!child.pid || child.exitCode !== null || child.signalCode !== null) return;
      if (process.platform === "win32") {
        const killer = spawn("taskkill", ["/PID", String(child.pid), "/T", "/F"], { windowsHide: true });
        killer.on("error", () => child.kill());
        killer.on("exit", code => { if (code !== 0) child.kill(); });
      } else {
        child.kill("SIGTERM");
        const fallback = setTimeout(() => child.kill("SIGKILL"), 3000);
        fallback.unref();
        child.once("close", () => clearTimeout(fallback));
      }
    };
    const timer = setTimeout(() => {
      stop();
      finish(() => reject(new Error(`comparison service timed out after ${timeoutSeconds} seconds`)));
    }, timeoutSeconds * 1000);

    child.stdout.setEncoding("utf8").on("data", (chunk) => {
      stdoutBuf += chunk;
    });
    child.stderr.setEncoding("utf8").on("data", (chunk) => {
      stderrBuf += chunk;
    });
    child.on("error", (e) => finish(() => reject(new Error(
      `Could not start Python "${pythonExec}" in "${cwd}": ${e.message}. ` +
      "Check numericalDiff.servicePythonPath and numericalDiff.serviceWorkingDirectory in VS Code settings."
    ))));
    child.on("close", (code) => {
      if (settled) return;
      if (code !== 0) {
        finish(() => reject(new Error(`service exited with code ${code} (Python: ${pythonExec}, directory: ${cwd}): ${stderrBuf}`)));
        return;
      }
      const firstLine = stdoutBuf.trim().split("\n")[0];
      if (!firstLine) {
        finish(() => reject(new Error("empty service response")));
        return;
      }
      try {
        const response = JSON.parse(firstLine) as CompareResponse;
        finish(() => resolve(response));
      } catch (e) {
        finish(() => reject(new Error(`invalid JSON response: ${String(e)}\n${firstLine}`)));
      }
    });

    child.stdin.on("error", e => {
      stop();
      finish(() => reject(e));
    });
    child.stdin.end(JSON.stringify(req) + "\n");
  });
}
