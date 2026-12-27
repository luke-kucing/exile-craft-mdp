import { api } from "./client";
import type { CraftSpec, SolveResponse, SolverMode } from "../types";
import type { WorkerSolvePayload } from "../workers/solverWorker";

const STORAGE_KEY = "exilecraft.compute_mode";

interface PendingCall {
  resolve: (value: unknown) => void;
  reject: (reason?: unknown) => void;
}

class WasmSolverClient {
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingCall>();

  private getWorker(): Worker {
    if (this.worker) return this.worker;
    if (typeof Worker === "undefined") {
      throw new Error("Web Workers are not available in this environment");
    }
    const w = new Worker(new URL("../workers/solverWorker.ts", import.meta.url), {
      type: "module",
    });
    w.onmessage = (event: MessageEvent<{ id: number; ok: boolean; data?: unknown; error?: string }>) => {
      const msg = event.data;
      const entry = this.pending.get(msg.id);
      if (!entry) return;
      this.pending.delete(msg.id);
      if (msg.ok) {
        entry.resolve(msg.data);
      } else {
        entry.reject(new Error(msg.error || "WASM worker execution failed"));
      }
    };
    w.onerror = (err) => {
      const message = err.message || "WASM worker crashed";
      for (const [, entry] of this.pending) {
        entry.reject(new Error(message));
      }
      this.pending.clear();
      this.worker = null;
    };
    this.worker = w;
    return w;
  }

  private postRequest<T>(msg: Record<string, unknown>): Promise<T> {
    const w = this.getWorker();
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
      });
      w.postMessage({ ...msg, id });
    });
  }

  async warmup(repoeDir?: string): Promise<void> {
    await this.postRequest({ type: "init", repoe_dir: repoeDir });
  }

  async solve(payload: WorkerSolvePayload): Promise<SolveResponse> {
    return this.postRequest<SolveResponse>({ type: "solve", payload });
  }
}

const singleton = new WasmSolverClient();

export function isWasmComputeEnabled(): boolean {
  if (typeof window === "undefined") return false;
  try {
    return window.localStorage.getItem(STORAGE_KEY) === "wasm";
  } catch {
    return false;
  }
}

export function setWasmComputeEnabled(enabled: boolean): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, enabled ? "wasm" : "server");
  } catch {
    // ignore storage quota / privacy mode errors
  }
}

export async function wasmWarmup(repoeDir?: string): Promise<void> {
  try {
    await singleton.warmup(repoeDir);
  } catch (err) {
    console.warn("[ExileCraft WASM] Warmup failed; will fall back to server if needed:", err);
  }
}

export async function wasmSolveCraft(params: {
  spec: CraftSpec;
  repoe_dir?: string;
  prices_override?: Record<string, number>;
  budget?: number;
  max_policy_rows?: number;
  include_analytics?: boolean;
  max_states_override?: number;
  solver_mode?: SolverMode;
}): Promise<SolveResponse> {
  try {
    return await singleton.solve({
      spec: params.spec,
      repoe_dir: params.repoe_dir,
      prices_override: params.prices_override,
      budget: params.budget,
      max_states_override: params.max_states_override,
      solver_mode: params.solver_mode ?? "auto",
      top_playbook_rows: params.max_policy_rows ?? 24,
      include_analytics: params.include_analytics ?? true,
    });
  } catch (err) {
    console.warn("[ExileCraft WASM] Falling back to HTTP server solver:", err);
    const serverResp = await api.solveCraft(params);
    return {
      ...serverResp,
      compute_backend: "server",
    };
  }
}
