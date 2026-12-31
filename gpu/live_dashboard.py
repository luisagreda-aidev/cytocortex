"""
Zero-Dependency Real-Time Web Dashboard for RunPod Proxy URLs:
  https://<RUNPOD_POD_ID>-8080.proxy.runpod.net

Displays live:
  - GPU telemetry (`nvidia-smi`: GPU name, utilization %, VRAM, temperature, power draw)
  - Live SVG charts of `train_ce`, `val_ce`, `tok/s`, and `ShuntGate write_rate`
  - Active run status, tokens processed, ETA, and estimated USD cost spent
  - Phase-0 Gate-1 benchmark comparison cards (CytoCortex vs Transformer vs DeltaNet)
  - Live scrolling stdout tail of the active training log

Usage:
  python3 gpu/live_dashboard.py --watch-dir /workspace --port 8080 --cost-per-hr 0.69
"""
import argparse
import html
import json
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List


def _read_gpu_stats() -> Dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "util_pct": float(parts[1]),
            "vram_used_gb": round(float(parts[2]) / 1024.0, 2),
            "vram_total_gb": round(float(parts[3]) / 1024.0, 2),
            "temp_c": float(parts[4]),
            "power_w": float(parts[5]),
        }
    except Exception:
        return {"name": "N/A", "util_pct": 0, "vram_used_gb": 0, "vram_total_gb": 0, "temp_c": 0, "power_w": 0}


def _collect_state(watch_dir: Path, cost_per_hr: float, start_ts: float) -> Dict:
    runs = []
    runs_root = watch_dir / "runs"
    if runs_root.exists():
        for d in sorted(runs_root.iterdir()):
            if not d.is_dir():
                continue
            mp = d / "metrics.jsonl"
            sp = d / "run_summary.json"
            recs = []
            if mp.exists():
                for line in mp.read_text(encoding="utf-8", errors="ignore").splitlines()[-500:]:
                    line = line.strip()
                    if line:
                        try:
                            recs.append(json.loads(line))
                        except Exception:
                            pass
            summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
            runs.append({"name": d.name, "records": recs, "summary": summary})

    benches = {}
    for p in sorted(watch_dir.glob("bench_*/phase0_bench.json")):
        try:
            benches[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass

    log_tail = ""
    for cand in [watch_dir / "live.log", watch_dir / "train.log"]:
        if cand.exists():
            lines = cand.read_text(encoding="utf-8", errors="ignore").splitlines()
            log_tail = "\n".join(lines[-45:])
            break

    elapsed_hr = max(0.0, (time.time() - start_ts) / 3600.0)
    return {
        "pod_id": os.environ.get("RUNPOD_POD_ID", "local"),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "gpu": _read_gpu_stats(),
        "cost_per_hr": cost_per_hr,
        "est_usd_session": round(elapsed_hr * cost_per_hr, 4),
        "runs": runs,
        "benches": benches,
        "log_tail": log_tail,
    }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CytoCortex v1.2 — Live RunPod Telemetry</title>
<style>
  :root { --bg:#0b0f14; --card:#131a23; --bd:#223041; --txt:#e6edf3; --mut:#8b9bb0; --acc:#2dd4bf; --warn:#f59e0b; --ok:#22c55e; }
  * { box-sizing:border-box; }
  body { margin:0; padding:18px; background:var(--bg); color:var(--txt); font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }
  h1 { margin:0 0 4px; font-size:20px; display:flex; align-items:center; gap:10px; }
  .pill { font-size:12px; padding:3px 9px; border-radius:999px; background:#0d3b38; color:var(--acc); border:1px solid #165e59; }
  .sub { color:var(--mut); font-size:13px; margin-bottom:16px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:14px; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:14px; }
  .lbl { font-size:11px; text-transform:uppercase; letter-spacing:.06em; color:var(--mut); }
  .val { font-size:22px; font-weight:700; margin-top:4px; color:var(--txt); }
  .small { font-size:12px; color:var(--mut); margin-top:2px; }
  table { width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }
  th,td { text-align:left; padding:7px 8px; border-bottom:1px solid var(--bd); }
  th { color:var(--mut); font-weight:600; font-size:11px; text-transform:uppercase; }
  pre { background:#070a0e; border:1px solid var(--bd); border-radius:8px; padding:12px; font-size:12px; line-height:1.45; overflow-x:auto; max-height:320px; color:#c9d7e6; }
  svg { width:100%; height:190px; background:#0a0e13; border-radius:8px; border:1px solid var(--bd); margin-top:8px; }
</style>
</head>
<body>
  <h1>CytoCortex v1.2 — Live RunPod GPU Console <span class="pill" id="liveBadge">LIVE · 3s</span></h1>
  <div class="sub" id="metaLine">Connecting to telemetry...</div>

  <div class="grid">
    <div class="card"><div class="lbl">GPU Hardware</div><div class="val" id="gpuName">—</div><div class="small" id="gpuTemp">—</div></div>
    <div class="card"><div class="lbl">GPU Util / VRAM</div><div class="val" id="gpuUtil">—</div><div class="small" id="gpuVram">—</div></div>
    <div class="card"><div class="lbl">Active Run / Throughput</div><div class="val" id="runTps">—</div><div class="small" id="runStep">—</div></div>
    <div class="card"><div class="lbl">Train / Best Val CE</div><div class="val" id="runLoss">—</div><div class="small" id="runCost">—</div></div>
  </div>

  <div class="card" style="margin-bottom:14px;">
    <div class="lbl">Live Loss Curves — All Runs (CytoCortex teal · Transformer amber · DeltaNet violet · Val dots)</div>
    <svg id="lossSvg" viewBox="0 0 800 210" preserveAspectRatio="none"></svg>
    <div id="runsTable" class="small" style="margin-top:10px;"></div>
  </div>

  <div class="card" style="margin-bottom:14px;" id="benchCard">
    <div class="lbl">Phase-0 Gate-1 Speed &amp; KV-Cache Benchmarks</div>
    <div id="benchBody" class="small">Waiting for benchmark JSON...</div>
  </div>

  <div class="card">
    <div class="lbl">Live Console Log Tail</div>
    <pre id="logPre">Waiting for log output...</pre>
  </div>

<script>
function runColor(name, idx) {
  if (name.includes('cyto')) return '#2dd4bf';
  if (name.includes('trans')) return '#f59e0b';
  if (name.includes('delta')) return '#a78bfa';
  return ['#2dd4bf','#f59e0b','#a78bfa','#38bdf8'][idx % 4];
}

function drawChart(runs) {
  const svg = document.getElementById('lossSvg');
  const validRuns = (runs || []).filter(r => r.records && r.records.length >= 2);
  if (!validRuns.length) {
    svg.innerHTML = '<text x="20" y="105" fill="#8b9bb0" font-size="13">Waiting for >= 2 training steps...</text>';
    return;
  }
  const allY = [], allX = [];
  for (const run of validRuns) {
    for (const r of run.records) {
      if (Number.isFinite(r.train_ce)) allY.push(r.train_ce);
      if (Number.isFinite(r.val_ce)) allY.push(r.val_ce);
      if (Number.isFinite(r.tokens_seen)) allX.push(r.tokens_seen);
    }
  }
  const minY = Math.min(...allY) * 0.98, maxY = Math.max(...allY) * 1.02;
  const maxX = Math.max(1, ...allX);
  const spanY = Math.max(1e-4, maxY - minY);
  const W = 800, H = 210, pad = 26;
  const sx = (tok) => pad + (tok / maxX) * (W - 2*pad);
  const sy = (v) => H - pad - ((v - minY) / spanY) * (H - 2*pad);
  let body = `
    <line x1="${pad}" y1="${pad}" x2="${W-pad}" y2="${pad}" stroke="#1f2c3b" stroke-dasharray="3"/>
    <line x1="${pad}" y1="${H-pad}" x2="${W-pad}" y2="${H-pad}" stroke="#1f2c3b"/>
    <text x="${pad}" y="${pad-7}" fill="#8b9bb0" font-size="11">CE ${maxY.toFixed(3)}</text>
    <text x="${pad}" y="${H-7}" fill="#8b9bb0" font-size="11">CE ${minY.toFixed(3)} · 0M → ${(maxX/1e6).toFixed(1)}M tok</text>
  `;
  validRuns.forEach((run, idx) => {
    const col = runColor(run.name, idx);
    const pts = run.records.map(r => `${sx(r.tokens_seen).toFixed(1)},${sy(r.train_ce).toFixed(1)}`).join(' ');
    body += `<polyline fill="none" stroke="${col}" stroke-width="2.2" points="${pts}"/>`;
    for (const r of run.records) {
      if (Number.isFinite(r.val_ce)) {
        body += `<circle cx="${sx(r.tokens_seen).toFixed(1)}" cy="${sy(r.val_ce).toFixed(1)}" r="4" fill="${col}" stroke="#0b0f14" stroke-width="1"/>`;
      }
    }
  });
  svg.innerHTML = body;
}

async function refresh() {
  try {
    const res = await fetch('/api/state', {cache:'no-store'});
    const d = await res.json();
    document.getElementById('metaLine').textContent = `Pod: ${d.pod_id}  ·  Updated: ${d.timestamp}  ·  Rate: $${d.cost_per_hr.toFixed(2)}/hr`;
    const g = d.gpu;
    document.getElementById('gpuName').textContent = g.name;
    document.getElementById('gpuTemp').textContent = `${g.temp_c}°C  ·  ${g.power_w} W`;
    document.getElementById('gpuUtil').textContent = `${g.util_pct}%`;
    document.getElementById('gpuVram').textContent = `${g.vram_used_gb} / ${g.vram_total_gb} GB VRAM`;

    const nonEmpty = (d.runs || []).filter(r => r.records && r.records.length);
    let active = null;
    if (nonEmpty.length) {
      active = nonEmpty.reduce((a, b) => ((b.records[b.records.length-1].elapsed_sec || 0) >= 0 ? b : a));
      const last = active.records[active.records.length - 1];
      document.getElementById('runTps').textContent = `${Math.round(last.tok_per_sec).toLocaleString()} tok/s`;
      document.getElementById('runStep').textContent = `${active.name} · step ${last.step} (${(last.tokens_seen/1e6).toFixed(2)}M tok) · wr=${last.write_rate}`;
      const vals = active.records.filter(r => Number.isFinite(r.val_ce)).map(r => r.val_ce);
      const bestV = vals.length ? Math.min(...vals).toFixed(4) : '—';
      document.getElementById('runLoss').textContent = `${last.train_ce.toFixed(4)} / ${bestV}`;
      document.getElementById('runCost').textContent = `Session est: $${d.est_usd_session.toFixed(3)} · lr=${last.lr}`;
      drawChart(nonEmpty);
      let rt = '<table><tr><th>Run</th><th>Steps</th><th>Tokens</th><th>Last Train CE</th><th>Best Val CE</th><th>tok/s</th><th>Status</th></tr>';
      for (const r of nonEmpty) {
        const l = r.records[r.records.length - 1];
        const vs = r.records.filter(x => Number.isFinite(x.val_ce)).map(x => x.val_ce);
        const bv = vs.length ? Math.min(...vs).toFixed(4) : '—';
        const st = r.summary && r.summary.stop_reason ? r.summary.stop_reason : 'running';
        rt += `<tr><td style="color:${runColor(r.name,0)};font-weight:600">${r.name}</td><td>${l.step}</td><td>${(l.tokens_seen/1e6).toFixed(2)}M</td><td>${l.train_ce.toFixed(4)}</td><td><b>${bv}</b></td><td>${Math.round(l.tok_per_sec).toLocaleString()}</td><td>${st}</td></tr>`;
      }
      rt += '</table>';
      document.getElementById('runsTable').innerHTML = rt;
    } else {
      document.getElementById('runTps').textContent = 'Phase-0 Audit / Preparing';
      document.getElementById('runStep').textContent = 'Running Triton kernels & benchmarks...';
      document.getElementById('runCost').textContent = `Session est: $${d.est_usd_session.toFixed(3)}`;
    }

    const bkeys = Object.keys(d.benches);
    if (bkeys.length) {
      let htmlOut = '';
      for (const bk of bkeys) {
        const b = d.benches[bk];
        htmlOut += `<div style="margin-top:8px;font-weight:600;color:#2dd4bf">${bk} (Cyto/Trf speed ratio: ${b.cyto_vs_trf_speed_ratio}x)</div>`;
        htmlOut += '<table><tr><th>Arch</th><th>Params</th><th>tok/s</th><th>Peak VRAM</th><th>KV B/tok</th></tr>';
        for (const [arch, m] of Object.entries(b.models || {})) {
          htmlOut += `<tr><td>${arch}</td><td>${(m.params/1e6).toFixed(2)}M</td><td><b>${Math.round(m.tok_per_sec).toLocaleString()}</b></td><td>${m.peak_vram_gb} GB</td><td>${m.kv_bytes_per_tok}</td></tr>`;
        }
        htmlOut += '</table>';
      }
      document.getElementById('benchBody').innerHTML = htmlOut;
    }

    if (d.log_tail) {
      const pre = document.getElementById('logPre');
      pre.textContent = d.log_tail;
      pre.scrollTop = pre.scrollHeight;
    }
  } catch (e) {}
}
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch-dir", type=str, default="/workspace")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--cost-per-hr", type=float, default=0.69)
    args = ap.parse_args()

    watch_dir = Path(args.watch_dir)
    start_ts = time.time()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *a):
            return

        def do_GET(self):
            if self.path.startswith("/api/state"):
                body = json.dumps(_collect_state(watch_dir, args.cost_per_hr, start_ts)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    pod_id = os.environ.get("RUNPOD_POD_ID", "")
    url = f"https://{pod_id}-{args.port}.proxy.runpod.net" if pod_id else f"http://localhost:{args.port}"
    print(f"[DASHBOARD LIVE] {url}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
