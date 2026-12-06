export type ModelKey = "sdxl" | "sd15";
export type Mode = "text" | "image";

export type Health = {
  ok: boolean;
  torch: boolean;
  diffusers: boolean;
  device: string | null;
  loaded_model: string | null;
  loaded_lora: string | null;
  detail: string;
};

export type Presets = {
  models: Array<{
    key: ModelKey;
    label: string;
    blurb: string;
    default_steps: number;
    default_guidance: number;
    default_resolution: number;
    aspects: Record<string, { width: number; height: number }>;
  }>;
  aspects: Array<{ key: string; label: string; ratio: string }>;
  styles: Array<{ key: string; label: string }>;
  schedulers: Array<{ key: string; label: string }>;
  default_negative: string;
};

export type Generation = {
  id: string;
  seed: number;
  width: number;
  height: number;
  model: ModelKey;
  mode: Mode;
  prompt: string;
  composed_prompt: string;
  negative_prompt: string;
  style: string;
  steps: number;
  guidance: number;
  strength: number | null;
  scheduler: string;
  lora: string | null;
  elapsed_ms: number;
  image_url: string;
};

export type DatasetReport = {
  ok: boolean;
  images: number;
  captions: number;
  missing_captions: string[];
  unreadable: string[];
  warnings: string[];
  error: string | null;
  path?: string;
};

export type LoraItem = {
  name: string;
  model: string | null;
  resolution: number | null;
  rank: number | null;
};

export type TrainConfigResult = {
  config_path: string;
  command: string;
  output_dir: string;
  report: DatasetReport;
};
