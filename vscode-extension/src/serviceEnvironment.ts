import { existsSync } from "fs";
import * as path from "path";

export function resolveServiceDirectory(
  configured: string,
  workspaceRoot: string,
  developmentExtensionPath?: string
): string {
  if (configured && configured !== ".") {
    return path.resolve(workspaceRoot, configured);
  }

  const roots = [workspaceRoot];
  if (developmentExtensionPath) {
    roots.push(developmentExtensionPath);
  }
  for (const root of roots) {
    let candidate = path.resolve(root);
    while (true) {
      if (existsSync(path.join(candidate, "numerical_diff", "server.py"))
        && existsSync(path.join(candidate, "pyproject.toml"))) {
        return candidate;
      }
      const parent = path.dirname(candidate);
      if (parent === candidate) break;
      candidate = parent;
    }
  }
  return workspaceRoot;
}
