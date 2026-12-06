"use client";

import { useState } from "react";
import { toast } from "sonner";

import { ApiError, saveTrainConfig, validateDataset } from "@/lib/api";
import type { DatasetReport, ModelKey } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

const DEFAULTS = {
  model: "sd15" as ModelKey,
  dataset: "data/example-dataset",
  output_name: "my-style",
  rank: 8,
  learning_rate: 0.0001,
  epochs: 20,
  batch_size: 1,
  gradient_accumulation_steps: 4,
  mixed_precision: "fp16",
  seed: 17,
};

export function TrainBench() {
  const [model, setModel] = useState<ModelKey>(DEFAULTS.model);
  const [dataset, setDataset] = useState(DEFAULTS.dataset);
  const [outputName, setOutputName] = useState(DEFAULTS.output_name);
  const [rank, setRank] = useState(DEFAULTS.rank);
  const [learningRate, setLearningRate] = useState(DEFAULTS.learning_rate);
  const [epochs, setEpochs] = useState(DEFAULTS.epochs);
  const [report, setReport] = useState<DatasetReport | null>(null);
  const [command, setCommand] = useState(
    "python -m proxyfirefly train run --config configs/local-lora.yaml",
  );
  const [saved, setSaved] = useState<string | null>(null);
  const [busy, setBusy] = useState<"check" | "save" | null>(null);
  const [error, setError] = useState<string | null>(null);

  const resolution = model === "sdxl" ? 1024 : 512;

  function payload() {
    return {
      model,
      dataset,
      output_name: outputName,
      rank,
      learning_rate: learningRate,
      epochs,
      batch_size: 1,
      gradient_accumulation_steps: 4,
      mixed_precision: "fp16",
      seed: 17,
      gradient_checkpointing: true,
      flip: true,
      caption_dropout: 0.1,
    };
  }

  async function check() {
    setBusy("check");
    setError(null);
    try {
      setReport(await validateDataset(dataset));
    } catch (caught) {
      const message = caught instanceof ApiError ? caught.message : "Could not read that folder.";
      setError(message);
      setReport(null);
    } finally {
      setBusy(null);
    }
  }

  async function save() {
    setBusy("save");
    setError(null);
    try {
      const result = await saveTrainConfig(payload());
      setCommand(result.command);
      setSaved(result.config_path);
      setReport(result.report);
      toast.success("Wrote configs/local-lora.yaml");
    } catch (caught) {
      const message = caught instanceof ApiError ? caught.message : "Could not write the config.";
      setError(message);
    } finally {
      setBusy(null);
    }
  }

  async function copyCommand() {
    await navigator.clipboard.writeText(command);
    toast.success("Command copied");
  }

  return (
    <main className="mx-auto grid w-full min-w-0 max-w-6xl gap-6 px-4 py-6 lg:grid-cols-[minmax(0,1fr)_22rem] lg:px-8">
      <section className="min-w-0 space-y-6">
        <div className="max-w-2xl">
          <p className="font-heading text-4xl text-foreground">Train a LoRA when you are ready.</p>
          <p className="mt-3 text-sm leading-relaxed text-muted-foreground">
            The base model stays frozen. Training learns a small PyTorch update to the UNet attention layers, so a
            style or a subject can be sampled later without retraining the whole network. This page writes the config
            and checks the dataset. The run itself stays in a terminal, where a long GPU job belongs.
          </p>
        </div>

        <ol className="grid gap-3 sm:grid-cols-3">
          {[
            ["1", "Collect pictures", "15 to 40 images of one style or subject. png, jpg, or webp."],
            ["2", "Caption each one", "A bowl.png next to bowl.txt, or a metadata.jsonl file."],
            ["3", "Run the command", "PyTorch downloads the base weights on the first run, then trains."],
          ].map(([step, title, copy]) => (
            <li key={step} className="rounded-2xl bg-card p-4 ring-1 ring-border">
              <p className="font-heading text-2xl text-primary">{step}</p>
              <p className="mt-2 text-sm font-medium">{title}</p>
              <p className="mt-1 text-xs leading-relaxed text-muted-foreground">{copy}</p>
            </li>
          ))}
        </ol>

        <div className="rounded-3xl bg-card p-5 ring-1 ring-border">
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-2 sm:col-span-2">
              <Label htmlFor="dataset">Dataset folder</Label>
              <Input id="dataset" value={dataset} onChange={(event) => setDataset(event.target.value)} />
              <p className="text-xs text-muted-foreground">A path inside the project, such as data/my-style.</p>
            </div>
            <div className="space-y-2">
              <Label>Base model</Label>
              <Select
                value={model}
                onValueChange={(value) => {
                  if (value === "sdxl" || value === "sd15") {
                    setModel(value);
                    setEpochs(value === "sdxl" ? 10 : 20);
                  }
                }}
              >
                <SelectTrigger className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="sd15">Stable Diffusion 1.5 · 512</SelectItem>
                  <SelectItem value="sdxl">SDXL 1.0 · 1024</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-2">
              <Label htmlFor="name">Adapter name</Label>
              <Input id="name" value={outputName} onChange={(event) => setOutputName(event.target.value)} />
            </div>
            <div className="space-y-2">
              <Label htmlFor="rank">LoRA rank</Label>
              <Input
                id="rank"
                type="number"
                min={1}
                max={128}
                value={rank}
                onChange={(event) => setRank(Number(event.target.value))}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="epochs">Epochs</Label>
              <Input
                id="epochs"
                type="number"
                min={1}
                max={200}
                value={epochs}
                onChange={(event) => setEpochs(Number(event.target.value))}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="lr">Learning rate</Label>
              <Input
                id="lr"
                type="number"
                step="0.00001"
                value={learningRate}
                onChange={(event) => setLearningRate(Number(event.target.value))}
              />
            </div>
            <div className="space-y-2">
              <Label>Resolution</Label>
              <Input value={String(resolution)} readOnly />
            </div>
          </div>
          {error ? <p className="mt-4 text-sm text-destructive">{error}</p> : null}
          <div className="mt-5 flex flex-wrap gap-2">
            <Button type="button" variant="outline" disabled={busy !== null} onClick={() => void check()}>
              {busy === "check" ? "Checking" : "Check dataset"}
            </Button>
            <Button type="button" disabled={busy !== null} onClick={() => void save()}>
              {busy === "save" ? "Writing" : "Write config"}
            </Button>
          </div>
        </div>

        {report ? (
          <div className="rounded-2xl bg-card p-4 text-sm ring-1 ring-border">
            <p className="font-medium">{report.ok ? "Dataset is ready." : "Dataset needs a fix."}</p>
            <p className="mt-1 text-muted-foreground">
              {report.captions} captioned of {report.images} images.
            </p>
            {report.error ? <p className="mt-2 text-destructive">{report.error}</p> : null}
            {report.missing_captions.length > 0 ? (
              <p className="mt-2 text-muted-foreground">Missing captions: {report.missing_captions.join(", ")}</p>
            ) : null}
            {report.unreadable.length > 0 ? (
              <p className="mt-2 text-muted-foreground">Unreadable: {report.unreadable.join(", ")}</p>
            ) : null}
            {report.warnings.map((warning) => (
              <p key={warning} className="mt-2 text-muted-foreground">
                {warning}
              </p>
            ))}
          </div>
        ) : null}
      </section>

      <aside className="h-fit min-w-0 space-y-4 rounded-3xl bg-card p-5 ring-1 ring-border">
        <div>
          <p className="text-sm font-medium">Run this when you want to train</p>
          <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
            From the project folder, with the virtualenv active. The browser writes the config. Training starts in the terminal.
          </p>
        </div>
        <pre className="max-w-full overflow-x-auto whitespace-pre-wrap break-words rounded-2xl bg-background p-3 text-xs leading-relaxed text-foreground">
          {command}
        </pre>
        <Button type="button" variant="outline" className="w-full" onClick={() => void copyCommand()}>
          Copy command
        </Button>
        <dl className="space-y-2 text-xs text-muted-foreground">
          <div className="flex min-w-0 justify-between gap-3">
            <dt className="shrink-0">Config</dt>
            <dd className="min-w-0 break-all text-right">{saved ?? "configs/local-lora.yaml"}</dd>
          </div>
          <div className="flex min-w-0 justify-between gap-3">
            <dt className="shrink-0">Weights land in</dt>
            <dd className="min-w-0 break-all text-right">outputs/lora/{outputName || "my-style"}</dd>
          </div>
          <div className="flex min-w-0 justify-between gap-3">
            <dt className="shrink-0">Then</dt>
            <dd className="text-right">pick the adapter in the studio</dd>
          </div>
        </dl>
        <p className="text-xs leading-relaxed text-muted-foreground">
          SD 1.5 is the kinder first run, around 8 to 12 GB of GPU memory. SDXL wants more, closer to 16 GB with
          gradient checkpointing and a batch of one. CPU training works and is slow.
        </p>
      </aside>
    </main>
  );
}
