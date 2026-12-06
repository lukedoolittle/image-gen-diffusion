import { connection, NextResponse } from "next/server";

const ORIGIN = process.env.PROXYFIREFLY_API_ORIGIN ?? "http://127.0.0.1:47422";
const MAX_BYTES = 15 * 1024 * 1024;

const GET_EXACT = new Set(["health", "presets", "gallery", "loras"]);
const POST_EXACT = new Set(["generate", "dataset/validate", "train/config"]);

function allowed(method: string, parts: string[]): boolean {
  if (parts.some((part) => part === "" || part === "." || part === "..")) return false;
  const path = parts.join("/");
  if (method === "GET" && GET_EXACT.has(path)) return true;
  if (method === "POST" && POST_EXACT.has(path)) return true;
  if (
    method === "GET" &&
    parts.length === 2 &&
    parts[0] === "outputs" &&
    /^[A-Za-z0-9][A-Za-z0-9_-]{0,80}\.png$/.test(parts[1])
  ) {
    return true;
  }
  return false;
}

async function proxy(request: Request, parts: string[]) {
  await connection();
  if (!allowed(request.method, parts)) {
    return NextResponse.json({ detail: "Unknown sampler route." }, { status: 404 });
  }
  const length = Number(request.headers.get("content-length") ?? "0");
  if (Number.isFinite(length) && length > MAX_BYTES) {
    return NextResponse.json({ detail: "Upload is too large." }, { status: 413 });
  }
  const target = new URL(`${ORIGIN}/${parts.join("/")}`);
  target.search = new URL(request.url).search;
  const headers = new Headers();
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);
  try {
    const response = await fetch(target, {
      method: request.method,
      headers,
      body: request.method === "GET" || request.method === "HEAD" ? undefined : await request.arrayBuffer(),
      cache: "no-store",
      signal: AbortSignal.timeout(15 * 60 * 1000),
    });
    const payload = await response.arrayBuffer();
    const outgoing = new Headers();
    const responseType = response.headers.get("content-type");
    if (responseType) outgoing.set("content-type", responseType);
    outgoing.set("cache-control", "no-store");
    return new NextResponse(payload, { status: response.status, headers: outgoing });
  } catch {
    return NextResponse.json(
      {
        detail:
          "The PyTorch sampler is not running. From the project folder, run npm run dev so the studio and the sampler start together.",
      },
      { status: 503 },
    );
  }
}

type Context = { params: Promise<{ path: string[] }> };

export async function GET(request: Request, context: Context) {
  const { path } = await context.params;
  return proxy(request, path);
}

export async function POST(request: Request, context: Context) {
  const { path } = await context.params;
  return proxy(request, path);
}
