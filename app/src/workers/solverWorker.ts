/// <reference lib="webworker" />

import type { CraftSpec, SolveResponse, SolverMode } from "../types";

interface WasmExports {
  memory: WebAssembly.Memory;
  wasm_alloc: (len: number) => number;
  wasm_dealloc: (ptr: number, len: number) => void;
  wasm_version: () => bigint;
  wasm_init_dataset: (ptr: number, len: number) => bigint;
  wasm_solve_craft: (ptr: number, len: number) => bigint;
}

export interface WorkerSolvePayload {
  spec: CraftSpec;
  repoe_dir?: string;
  prices_override?: Record<string, number>;
  budget?: number;
  max_states_override?: number;
  solver_mode?: SolverMode;
  top_playbook_rows?: number;
  include_analytics?: boolean;
}

type WorkerRequest =
  | { type: "init"; id: number; repoe_dir?: string }
  | { type: "solve"; id: number; payload: WorkerSolvePayload };

type WorkerResponse =
  | { id: number; ok: true; data: unknown; solve_ms?: number }
  | { id: number; ok: false; error: string };

const encoder = new TextEncoder();
const decoder = new TextDecoder();

let wasmExports: WasmExports | null = null;
let wasmLoadPromise: Promise<WasmExports> | null = null;
let loadedBundleKey: string | null = null;
let hydratePromise: Promise<void> | null = null;

function readPackedJson<T>(exports: WasmExports, packed: bigint): T {
  const u64 = BigInt.asUintN(64, packed);
  const ptr = Number((u64 >> 32n) & 0xffffffffn);
  const len = Number(u64 & 0xffffffffn);
  if (ptr === 0 || len === 0) {
    throw new Error("WASM returned empty buffer");
  }
  const bytes = new Uint8Array(exports.memory.buffer, ptr, len);
  const text = decoder.decode(bytes);
  exports.wasm_dealloc(ptr, len);
  const parsed = JSON.parse(text) as T & { error?: string };
  if (parsed && typeof parsed === "object" && typeof parsed.error === "string") {
    throw new Error(parsed.error);
  }
  return parsed;
}

function callWasmJson<T>(
  exports: WasmExports,
  fn: (ptr: number, len: number) => bigint,
  payload: unknown
): T {
  const encoded = encoder.encode(JSON.stringify(payload));
  const ptr = exports.wasm_alloc(encoded.length);
  if (ptr === 0) {
    throw new Error("WASM allocation failed");
  }
  try {
    new Uint8Array(exports.memory.buffer, ptr, encoded.length).set(encoded);
    const packed = fn(ptr, encoded.length);
    return readPackedJson<T>(exports, packed);
  } finally {
    exports.wasm_dealloc(ptr, encoded.length);
  }
}

async function loadWasmModule(): Promise<WasmExports> {
  if (wasmExports) return wasmExports;
  if (wasmLoadPromise) return wasmLoadPromise;

  wasmLoadPromise = (async () => {
    const wasmUrl = "/wasm/exile_craft_mdp.wasm";
    const resp = await fetch(wasmUrl);
    if (!resp.ok) {
      throw new Error(`Failed to fetch WASM binary (${resp.status} ${resp.statusText})`);
    }
    let instantiated: WebAssembly.WebAssemblyInstantiatedSource;
    if (
      typeof WebAssembly.instantiateStreaming === "function" &&
      resp.headers.get("content-type")?.includes("application/wasm")
    ) {
      instantiated = await WebAssembly.instantiateStreaming(resp, {});
    } else {
      const buf = await resp.arrayBuffer();
      instantiated = await WebAssembly.instantiate(buf, {});
    }
    const exports = instantiated.instance.exports as unknown as WasmExports;
    wasmExports = exports;
    return exports;
  })();

  try {
    return await wasmLoadPromise;
  } catch (err) {
    wasmLoadPromise = null;
    throw err;
  }
}

async function ensureDatasetHydrated(repoeDir?: string): Promise<WasmExports> {
  const exports = await loadWasmModule();
  const desiredKey = repoeDir?.trim() || "__default__";

  if (loadedBundleKey === desiredKey) {
    return exports;
  }

  if (hydratePromise) {
    await hydratePromise;
    if (loadedBundleKey === desiredKey) {
      return exports;
    }
  }

  hydratePromise = (async () => {
    const query =
      desiredKey === "__default__"
        ? ""
        : `?repoe_dir=${encodeURIComponent(desiredKey)}`;
    const resp = await fetch(`/api/wasm/dataset-bundle${query}`);
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const errBody = (await resp.json()) as { error?: string };
        if (errBody?.error) detail = errBody.error;
      } catch {
        // ignore JSON parse errors
      }
      throw new Error(`Failed to fetch WASM dataset bundle: ${detail}`);
    }
    const bundle = await resp.json();
    callWasmJson<{ ok: boolean; base_items: number; mods: number }>(
      exports,
      exports.wasm_init_dataset,
      bundle
    );
    loadedBundleKey = desiredKey;
  })();

  try {
    await hydratePromise;
  } finally {
    hydratePromise = null;
  }

  return exports;
}

const workerScope = self as unknown as DedicatedWorkerGlobalScope;

workerScope.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === "init") {
      const exports = await ensureDatasetHydrated(msg.repoe_dir);
      const version = readPackedJson<Record<string, unknown>>(
        exports,
        exports.wasm_version()
      );
      const reply: WorkerResponse = { id: msg.id, ok: true, data: version };
      workerScope.postMessage(reply);
      return;
    }

    if (msg.type === "solve") {
      const exports = await ensureDatasetHydrated(msg.payload.repoe_dir);
      const t0 = performance.now();
      const rawResponse = callWasmJson<SolveResponse>(
        exports,
        exports.wasm_solve_craft,
        {
          spec: msg.payload.spec,
          prices_override: msg.payload.prices_override,
          budget: msg.payload.budget,
          max_states_override: msg.payload.max_states_override,
          solver_mode: msg.payload.solver_mode ?? "auto",
          top_playbook_rows: msg.payload.top_playbook_rows ?? 24,
          include_analytics: msg.payload.include_analytics ?? true,
        }
      );
      const solveMs = performance.now() - t0;
      const data: SolveResponse = {
        ...rawResponse,
        solve_ms: solveMs,
        compute_backend: "wasm",
      };
      const reply: WorkerResponse = {
        id: msg.id,
        ok: true,
        data,
        solve_ms: solveMs,
      };
      workerScope.postMessage(reply);
      return;
    }
  } catch (err) {
    const reply: WorkerResponse = {
      id: msg.id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
    workerScope.postMessage(reply);
  }
};
