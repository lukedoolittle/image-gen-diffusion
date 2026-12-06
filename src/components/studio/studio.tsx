"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";

import { ApiError, generate, getGallery, getHealth, getLoras, getPresets, mediaUrl } from "@/lib/api";
import type { Generation, Health, LoraItem, Mode, ModelKey, Presets } from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "cn";

const FALLBACK_NEGATIVE =
  "blurry, low resolution, watermark, text, extra limbs, distorted anatomy";

function sliderValue(value: number | readonly number[]) {
  return typeof value === "number" ? value : value[0];
}

export function Studio() {
  const fileRef = useRef<HTMLInputElement>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const [presets, setPresets] = useState<Presets | null>(null);
  const [loras, setLoras] = useState<LoraItem[]>([]);
  const [gallery, setGallery] = useState<Generation[]>([]);
  const [mode, setMode] = useState<Mode>("text");
  const [prompt, setPrompt] = useState("a small ember-colored ceramic bowl on a warm gray table");
  const [negative, setNegative] = useState(FALLBACK_NEGATIVE);
  const [model, setModel] = useState<ModelKey>("sdxl");
  const [style, setStyle] = useState("photograph");
  const [aspect, setAspect] = useState("square");
  const [steps, setSteps] = useState(30);
  const [guidance, setGuidance] = useState(6);
  const [strength, setStrength] = useState(0.55);
  const [scheduler, setScheduler] = useState("euler_a");
  const [seed, setSeed] = useState("");
  const [lora, setLora] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [current, setCurrent] = useState<Generation | null>(null);
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [nextHealth, nextPresets, nextGallery, nextLoras] = await Promise.all([
        getHealth(),
        getPresets(),
        getGallery(),
        getLoras(),
      ]);
      setHealth(nextHealth);
      setPresets(nextPresets);
      setGallery(nextGallery);
      setLoras(nextLoras);
      setOffline(false);
      setNegative((value) => (value === FALLBACK_NEGATIVE ? nextPresets.default_negative : value));
    } catch (caught) {
      setOffline(true);
      setError(caught instanceof Error ? caught.message : "The sampler is not running.");
    }
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void refresh();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [refresh]);

  useEffect(() => {
    if (!busy) return;
    const started = Date.now();
    const timer = window.setInterval(() => {
      setElapsed(Math.max(1, Math.round((Date.now() - started) / 1000)));
    }, 250);
    return () => window.clearInterval(timer);
  }, [busy]);

  useEffect(() => {
    return () => {
      if (preview?.startsWith("blob:")) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  const modelSpec = presets?.models.find((item) => item.key === model);
  const size = modelSpec?.aspects[aspect];

  const compatibleLoras = useMemo(
    () => loras.filter((item) => !item.model || item.model === model),
    [loras, model],
  );

  function chooseModel(next: string | null) {
    if (next !== "sdxl" && next !== "sd15") return;
    setModel(next);
    const spec = presets?.models.find((item) => item.key === next);
    if (spec) {
      setSteps(spec.default_steps);
      setGuidance(spec.default_guidance);
    }
    setLora("");
  }

  function chooseFile(next: File | null) {
    setFile(next);
    setPreview((currentUrl) => {
      if (currentUrl?.startsWith("blob:")) URL.revokeObjectURL(currentUrl);
      return next ? URL.createObjectURL(next) : null;
    });
    if (next) setMode("image");
  }

  async function adoptResult(item: Generation) {
    const response = await fetch(mediaUrl(item.image_url));
    const blob = await response.blob();
    chooseFile(new File([blob], `${item.id}.png`, { type: "image/png" }));
    setMode("image");
    setPrompt(item.prompt);
  }

  const sample = useCallback(async (nextSeed = seed) => {
    setError(null);
    if (!prompt.trim()) {
      setError("Write a prompt first.");
      return;
    }
    if (mode === "image" && !file) {
      setError("Add a starting image for remix.");
      return;
    }
    const body = new FormData();
    body.set("mode", mode);
    body.set("prompt", prompt.trim());
    body.set("negative_prompt", negative);
    body.set("model", model);
    body.set("style", style);
    body.set("aspect", aspect);
    body.set("steps", String(steps));
    body.set("guidance", String(guidance));
    body.set("strength", String(strength));
    body.set("scheduler", scheduler);
    body.set("seed", nextSeed.trim());
    body.set("lora", lora);
    if (mode === "image" && file) body.set("image", file);
    setBusy(true);
    setElapsed(0);
    try {
      const result = await generate(body);
      setCurrent(result);
      setSeed(String(result.seed));
      setGallery((items) => [result, ...items.filter((item) => item.id !== result.id)].slice(0, 60));
    } catch (caught) {
      const message = caught instanceof ApiError ? caught.message : "Sampling failed.";
      setError(message);
      toast.error(message);
    } finally {
      setBusy(false);
    }
  }, [aspect, file, guidance, lora, mode, model, negative, prompt, scheduler, seed, steps, strength, style]);

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
        event.preventDefault();
        void sample();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [sample]);

  const deviceLine = offline
    ? "Sampler offline"
    : !health
      ? "Checking PyTorch"
      : !health.torch || !health.diffusers
        ? "PyTorch stack not installed"
        : health.device === "cuda"
          ? "PyTorch on CUDA"
          : health.device === "mps"
            ? "PyTorch on Apple GPU"
            : "PyTorch on CPU";

  return (
    <main className="mx-auto grid w-full min-w-0 max-w-6xl gap-6 px-4 py-6 lg:grid-cols-[22rem_minmax(0,1fr)] lg:px-8">
      <section className="flex min-w-0 flex-col gap-5 rounded-3xl bg-card/80 p-4 ring-1 ring-border lg:p-5">
        <Tabs value={mode} onValueChange={(value) => setMode(value as Mode)}>
          <TabsList className="grid w-full grid-cols-2">
            <TabsTrigger value="text">Create</TabsTrigger>
            <TabsTrigger value="image">Remix</TabsTrigger>
          </TabsList>
        </Tabs>

        {mode === "image" ? (
          <div>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
                chooseFile(event.dataTransfer.files?.[0] ?? null);
              }}
              className="flex w-full items-center gap-3 rounded-2xl border border-dashed border-border bg-background/40 p-3 text-left"
            >
              {preview ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img src={preview} alt="Starting image" className="size-16 rounded-xl object-cover" />
              ) : (
                <span className="grid size-16 place-items-center rounded-xl bg-muted text-xs text-muted-foreground">
                  Image
                </span>
              )}
              <span>
                <span className="block text-sm text-foreground">Starting picture</span>
                <span className="block text-xs text-muted-foreground">Drop one here, or choose a file.</span>
              </span>
            </button>
            <input
              ref={fileRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              className="sr-only"
              onChange={(event) => chooseFile(event.target.files?.[0] ?? null)}
            />
          </div>
        ) : null}

        <div className="space-y-2">
          <Label htmlFor="prompt">Prompt</Label>
          <Textarea
            id="prompt"
            value={prompt}
            onChange={(event) => setPrompt(event.target.value)}
            placeholder="Describe the picture you want."
            className="min-h-32 font-heading text-lg leading-snug"
          />
        </div>

        <div className="space-y-2">
          <p className="text-sm font-medium">Style</p>
          <div className="flex flex-wrap gap-2">
            {(presets?.styles ?? [{ key: "none", label: "None" }, { key: "photograph", label: "Photograph" }]).map(
              (item) => (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => setStyle(item.key)}
                  className={cn(
                    "rounded-full px-3 py-1 text-xs ring-1 ring-border",
                    style === item.key ? "bg-primary text-primary-foreground" : "text-muted-foreground",
                  )}
                >
                  {item.label}
                </button>
              ),
            )}
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <p className="text-sm font-medium">Frame</p>
            <span className="text-xs text-muted-foreground">
              {size ? `${size.width} × ${size.height}` : model === "sdxl" ? "1024" : "512"}
            </span>
          </div>
          <div className="grid grid-cols-5 gap-1">
            {(presets?.aspects ?? [
              { key: "square", label: "Square", ratio: "1:1" },
              { key: "portrait", label: "Portrait", ratio: "3:4" },
              { key: "landscape", label: "Landscape", ratio: "4:3" },
              { key: "story", label: "Story", ratio: "9:16" },
              { key: "wide", label: "Wide", ratio: "16:9" },
            ]).map((item) => (
              <button
                key={item.key}
                type="button"
                onClick={() => setAspect(item.key)}
                className={cn(
                  "rounded-xl px-1 py-2 text-center ring-1 ring-border",
                  aspect === item.key ? "bg-secondary text-foreground" : "text-muted-foreground",
                )}
              >
                <span className="block text-[11px]">{item.label}</span>
                <span className="block text-[10px] opacity-70">{item.ratio}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-2">
          <Label>Base model</Label>
          <Select value={model} onValueChange={chooseModel}>
            <SelectTrigger className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="sdxl">SDXL 1.0</SelectItem>
              <SelectItem value="sd15">Stable Diffusion 1.5</SelectItem>
            </SelectContent>
          </Select>
          <p className="text-xs leading-relaxed text-muted-foreground">
            {modelSpec?.blurb ??
              "SDXL for finished images. SD 1.5 when you want a lighter base for a first LoRA."}
          </p>
        </div>

        {mode === "image" ? (
          <div className="space-y-2">
            <div className="flex items-center justify-between text-sm">
              <span>How far to redraw</span>
              <span className="text-muted-foreground">{strength.toFixed(2)}</span>
            </div>
            <Slider min={0.05} max={1} step={0.01} value={[strength]} onValueChange={(value) => setStrength(sliderValue(value))} />
            <div className="flex justify-between text-[11px] text-muted-foreground">
              <span>Keep the picture</span>
              <span>Follow the prompt</span>
            </div>
          </div>
        ) : null}

        <details className="rounded-2xl bg-background/40 p-3 ring-1 ring-border">
          <summary className="cursor-pointer text-sm font-medium">Sampler</summary>
          <div className="mt-4 space-y-4">
            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span>Steps</span>
                <span className="text-muted-foreground">{steps}</span>
              </div>
              <Slider min={1} max={60} step={1} value={[steps]} onValueChange={(value) => setSteps(sliderValue(value))} />
            </div>
            <div className="space-y-2">
              <div className="flex justify-between text-sm">
                <span>Guidance</span>
                <span className="text-muted-foreground">{guidance.toFixed(1)}</span>
              </div>
              <Slider
                min={1}
                max={15}
                step={0.1}
                value={[guidance]}
                onValueChange={(value) => setGuidance(Number(sliderValue(value).toFixed(1)))}
              />
            </div>
            <div className="space-y-2">
              <Label>Scheduler</Label>
              <Select value={scheduler} onValueChange={(value) => value && setScheduler(value)}>
                <SelectTrigger className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(presets?.schedulers ?? [
                    { key: "euler_a", label: "Euler a" },
                    { key: "dpm", label: "DPM++ 2M Karras" },
                    { key: "ddim", label: "DDIM" },
                  ]).map((item) => (
                    <SelectItem key={item.key} value={item.key}>
                      {item.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-2">
              <Label htmlFor="seed">Seed</Label>
              <input
                id="seed"
                value={seed}
                onChange={(event) => setSeed(event.target.value.replace(/[^\d]/g, ""))}
                placeholder="Random when empty"
                className="h-9 w-full rounded-lg border border-input bg-transparent px-2.5 text-sm outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="negative">Negative prompt</Label>
              <Textarea id="negative" value={negative} onChange={(event) => setNegative(event.target.value)} />
            </div>
            <div className="space-y-2">
              <Label>LoRA</Label>
              <Select value={lora || "none"} onValueChange={(value) => setLora(!value || value === "none" ? "" : value)}>
                <SelectTrigger className="w-full">
                  <SelectValue placeholder="Base model only" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="none">Base model only</SelectItem>
                  {compatibleLoras.map((item) => (
                    <SelectItem key={item.name} value={item.name}>
                      {item.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              {loras.length === 0 ? (
                <p className="text-xs text-muted-foreground">Trained adapters show up here after a LoRA run.</p>
              ) : null}
            </div>
          </div>
        </details>

        {error ? <p className="text-sm text-destructive">{error}</p> : null}

        <Button type="button" size="lg" className="h-11 w-full" disabled={busy} onClick={() => void sample()}>
          {busy ? `Sampling · ${elapsed}s` : "Sample image"}
        </Button>
        <p className="text-center text-xs text-muted-foreground">
          {deviceLine}
          {health?.device === "cpu" && health.torch ? " · a 30-step image can take several minutes" : ""}
          {" · "}
          <span className="whitespace-nowrap">⌘/Ctrl + Enter</span>
        </p>
      </section>

      <section className="flex min-w-0 flex-col gap-4">
        {offline || (health && (!health.torch || !health.diffusers)) ? (
          <div className="rounded-2xl bg-card px-4 py-3 text-sm ring-1 ring-border">
            <p className="font-medium text-foreground">
              {offline ? "The sampler is not running." : "The PyTorch stack is not installed yet."}
            </p>
            <p className="mt-1 text-muted-foreground">
              {offline
                ? "Run npm run dev from the project folder. That starts this studio and the local PyTorch server."
                : health?.detail}
            </p>
          </div>
        ) : null}

        <div className="relative flex min-h-[420px] flex-1 items-center justify-center overflow-hidden rounded-3xl bg-card ring-1 ring-border">
          {current ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={mediaUrl(current.image_url)}
              alt={current.prompt}
              className={cn("max-h-[72vh] w-full object-contain", busy && "opacity-40")}
            />
          ) : (
            <div className="flex max-w-sm flex-col items-center px-6 text-center">
              <span className="firefly-glow mb-5 size-3 rounded-full bg-primary shadow-[0_0_28px_var(--primary)]" />
              <p className="font-heading text-3xl text-foreground">Describe a picture, then sample it.</p>
              <p className="mt-3 text-sm leading-relaxed text-muted-foreground">
                Create draws a new image from noise. Remix starts from a picture you already have and redraws it toward
                the prompt.
              </p>
            </div>
          )}
          {busy ? (
            <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-background/90 to-transparent p-5 text-sm">
              PyTorch is stepping the UNet · {elapsed}s
            </div>
          ) : null}
        </div>

        {current ? (
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <p className="font-heading text-xl text-foreground">{current.prompt}</p>
              <p className="mt-1 text-xs text-muted-foreground">
                seed {current.seed} · {current.width}×{current.height} · {(current.elapsed_ms / 1000).toFixed(1)}s
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <Button type="button" variant="outline" onClick={() => void sample(String(current.seed + 1))}>
                Vary seed
              </Button>
              <Button type="button" variant="outline" onClick={() => void adoptResult(current)}>
                Remix this
              </Button>
              <a
                href={mediaUrl(current.image_url)}
                download={`${current.id}.png`}
                className="inline-flex h-8 items-center rounded-lg border border-border px-2.5 text-sm"
              >
                Download
              </a>
            </div>
          </div>
        ) : null}

        {gallery.length > 0 ? (
          <div>
            <div className="mb-2 flex items-center justify-between">
              <p className="text-sm text-muted-foreground">Recent</p>
              <Badge variant="outline">{gallery.length}</Badge>
            </div>
            <div className="flex gap-2 overflow-x-auto pb-2">
              {gallery.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setCurrent(item);
                    setPrompt(item.prompt);
                    setSeed(String(item.seed));
                    setMode(item.mode);
                  }}
                  className={cn(
                    "shrink-0 overflow-hidden rounded-xl ring-1 ring-border",
                    current?.id === item.id && "ring-2 ring-primary",
                  )}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={mediaUrl(item.image_url)} alt="" className="size-20 object-cover" />
                </button>
              ))}
            </div>
          </div>
        ) : null}
      </section>
    </main>
  );
}
