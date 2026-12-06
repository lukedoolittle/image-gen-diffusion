import type {
  DatasetReport,
  Generation,
  Health,
  LoraItem,
  Presets,
  TrainConfigResult,
} from "@/lib/types";

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export function mediaUrl(path: string) {
  return `/backend${path.startsWith("/") ? path : `/${path}`}`;
}

async function read<T>(response: Response): Promise<T> {
  const data = (await response.json().catch(() => ({}))) as { detail?: unknown };
  if (!response.ok) {
    const detail = typeof data.detail === "string" ? data.detail : "The sampler could not finish that request.";
    throw new ApiError(detail, response.status);
  }
  return data as T;
}

export async function getHealth(): Promise<Health> {
  return read(await fetch("/backend/health", { cache: "no-store" }));
}

export async function getPresets(): Promise<Presets> {
  return read(await fetch("/backend/presets", { cache: "no-store" }));
}

export async function getGallery(): Promise<Generation[]> {
  const body = await read<{ items: Generation[] }>(await fetch("/backend/gallery", { cache: "no-store" }));
  return body.items;
}

export async function getLoras(): Promise<LoraItem[]> {
  const body = await read<{ items: LoraItem[] }>(await fetch("/backend/loras", { cache: "no-store" }));
  return body.items;
}

export async function generate(form: FormData): Promise<Generation> {
  return read(await fetch("/backend/generate", { method: "POST", body: form }));
}

export async function validateDataset(path: string): Promise<DatasetReport> {
  return read(
    await fetch("/backend/dataset/validate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ path }),
    }),
  );
}

export async function saveTrainConfig(body: Record<string, unknown>): Promise<TrainConfigResult> {
  return read(
    await fetch("/backend/train/config", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    }),
  );
}
