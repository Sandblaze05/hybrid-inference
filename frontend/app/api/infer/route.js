import { NextResponse } from "next/server";

const HF_API = process.env.API;

export async function POST(request) {
  try {
    const form = await request.formData();
    const file = form.get('file');
    if (!file) {
      return NextResponse.json({ error: 'No file provided' }, { status: 400 });
    }

    const forwardForm = new FormData();
    forwardForm.append('file', file, file.name || 'upload');

    const res = await fetch(`${HF_API}/infer`, {
      method: 'POST',
      body: forwardForm,
    });

    const contentType = res.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
      const data = await res.json();
      return NextResponse.json(data, { status: res.status });
    }

    // Fallback: stream through raw body
    const buf = await res.arrayBuffer();
    return new NextResponse(Buffer.from(buf), { status: res.status, headers: { 'content-type': contentType } });

  } catch (e) {
    return NextResponse.json({ error: e?.message || String(e) }, { status: 500 });
  }
}
