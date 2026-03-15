import { NextResponse } from "next/server";

const HF_API = process.env.API;

export async function GET() {
  try {
    const res = await fetch(`${HF_API}/health`, {
      cache: "no-store",
    });

    if (!res.ok) {
      return NextResponse.json({ status: "unavailable" }, { status: 503 });
    }

    const data = await res.json();
    return NextResponse.json(data);                    // { status: "ok", models_loaded: true }

  } catch {
    return NextResponse.json({ status: "unavailable" }, { status: 503 });
  }
}