"""
CytoCortex v2 — Live RunPod GPU Telemetry & Metabolic Token-Routing Dashboard (Port 8888).
Zero external dependencies (pure Python stdlib + nvidia-smi), auto-refreshing every 3s via RunPod Proxy!
"""
import argparse
import http.server
import json
import os
import subprocess
import time
from pathlib import Path

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>CytoCortex v2 — Live Metabolic Shunt-FFN Console</title>
<style>
  :root { --bg:#090d12; --card:#111822; --bd:#1f2c3d; --txt:#e6edf5; --mut:#8fa2b8; --teal:#14e0b8; --green:#4ade80; --amber:#f59e0b; --rose:#fb7185; --violet:#a78bfa; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--txt); font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; padding:18px; max-width:1280px; margin:0 auto; }
  header { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; margin-bottom:16px; }
  h1 { font-size:20px; font-weight:700; letter-spacing:-0.3px; }
  .pill { background:#0c2d25; color:var(--green); border:1px solid #165e46; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600; }
  .sub { color:var(--mut); font-size:12px; margin-top:3px; }
  .grid4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; margin-bottom:14px; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:14px 16px; margin-bottom:14px; }
  .lbl { color:var(--mut); font-size:11px; text-transform:uppercase; letter-spacing:.6px; margin-bottom:6px; font-weight:600; }
  .big { font-size:24px; font-weight:700; }
  .small { color:var(--mut); font-size:12px; margin-top:4px; }
  table { width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }
  th, td { text-align:left; padding:7px 8px; border-bottom:1px solid #1a2433; }
  th { color:var(--mut); font-size:11px; text-transform:uppercase; font-weight:600; }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .c-trf { color:var(--amber); font-weight:600; }
  .c-v13 { color:var(--teal); font-weight:600; }
  .c-v2s { color:var(--green); font-weight:700; }
  .c-v2r { color:var(--rose); font-weight:600; }
  .tokwrap { display:flex; flex-wrap:wrap; gap:4px; margin-top:10px; font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:12.5px; line-height:1.8; }
  .tok { padding:1px 5px; border-radius:4px; border:1px solid rgba(255,255,255,0.08); }
  svg { width:100%; height:250px; background:#0b1018; border-radius:8px; border:1px solid #1a2433; display:block; }
  .legend { display:flex; flex-wrap:wrap; gap:14px; margin-top:8px; font-size:12px; color:var(--mut); }
  .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:middle; }
</style>
</head>
<body>
<header>
  <div>
    <h1>CytoCortex v2 — Live Metabolic Shunt-FFN Console <span class="pill" id="liveBadge">LIVE · 3s</span></h1>
    <div class="sub" id="metaLine">Connecting to RunPod GPU telemetry...</div>
  </div>
</header>

<div class="grid4">
  <div class="card"><div class="lbl">GPU Hardware</div><div class="big" id="gpuName">—</div><div class="small" id="gpuTemp">—</div></div>
  <div class="card"><div class="lbl">GPU Util / VRAM</div><div class="big" id="gpuUtil">—</div><div class="small" id="gpuVram">—</div></div>
  <div class="card"><div class="lbl">Active Run / Speed</div><div class="big" id="actSpeed">—</div><div class="small" id="actDetail">—</div></div>
  <div class="card"><div class="lbl">Metabolic FFN Active / Val CE</div><div class="big" id="actMeta">—</div><div class="small" id="actCost">—</div></div>
</div>

<div class="card">
  <div class="lbl">LIVE 4-WAY FINEWEB-EDU LOSS CURVES (TRANSFORMER AMBER · V1.3 DENSE TEAL · V2 SHUNT-FFN GREEN · V2 RANDOM-SKIP ROSE)</div>
  <svg id="chart" viewBox="0 0 960 250"></svg>
  <div class="legend">
    <span><span class="dot" style="background:var(--amber)"></span>Transformer (Flash-SDPA)</span>
    <span><span class="dot" style="background:var(--teal)"></span>CytoCortex v1.3 (100% Dense FFN)</span>
    <span><span class="dot" style="background:var(--green)"></span>CytoCortex v2 (Causal Shunt-FFN)</span>
    <span><span class="dot" style="background:var(--rose)"></span>CytoCortex v2 (Random-Skip Control)</span>
  </div>
  <table id="raceTable">
    <thead><tr><th>Arm</th><th class="num">Params</th><th class="num">Tokens</th><th class="num">FFN Active</th><th class="num">Train CE</th><th class="num">Best Val CE (PPL)</th><th class="num">Tok/s</th><th class="num">Status</th></tr></thead>
    <tbody><tr><td colspan="8" style="color:var(--mut)">Waiting for race metrics...</td></tr></tbody>
  </table>
</div>

<div class="card" id="tokCard" style="display:none">
  <div class="lbl">TOKEN-LEVEL METABOLIC INTERPRETABILITY — GREEN = HEAVY SWIGLU FFN (HIGH SURPRISAL) · DARK = METABOLIC SKIP (0 DENSE FFN FLOPS)</div>
  <div class="small" id="tokStats">—</div>
  <div class="tokwrap" id="tokWrap"></div>
</div>

<div class="card">
  <div class="lbl">EXP-P13a PHASE-0 SPEED & FLOP BENCHMARKS (50M / 150M / 350M · 2K → 32K)</div>
  <div id="benchBox" style="color:var(--mut);font-size:13px">Waiting for v2_speed_bench.json...</div>
</div>

<script>
const COLORS = {
  transformer: "#f59e0b",
  cytocortex_v13_dense: "#14e0b8",
  cytocortex_v2_shunt: "#4ade80",
  cytocortex_v2_random: "#fb7185",
};
const CLS = {
  transformer: "c-trf",
  cytocortex_v13_dense: "c-v13",
  cytocortex_v2_shunt: "c-v2s",
  cytocortex_v2_random: "c-v2r",
};

function renderChart(runs) {
  const svg = document.getElementById("chart");
  let minY = 999, maxY = 0, maxX = 1;
  for (const r of Object.values(runs)) {
    for (const p of r.points || []) {
      const y = p.val_ce || p.train_ce;
      if (!y || !isFinite(y)) continue;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (p.tokens > maxX) maxX = p.tokens;
    }
  }
  if (minY > maxY) { svg.innerHTML = '<text x="20" y="130" fill="#8fa2b8" font-size="13">Waiting for training steps...</text>'; return; }
  const pad = Math.max(0.15, (maxY - minY) * 0.1);
  minY -= pad; maxY += pad;
  const W = 960, H = 250, L = 46, R = 16, T = 16, B = 24;
  const sx = x => L + (x / Math.max(1, maxX)) * (W - L - R);
  const sy = y => T + (1 - (y - minY) / Math.max(1e-6, maxY - minY)) * (H - T - B);
  let out = `<text x="6" y="24" fill="#8fa2b8" font-size="11">${maxY.toFixed(2)}</text>` +
            `<text x="6" y="${H-26}" fill="#8fa2b8" font-size="11">${minY.toFixed(2)}</text>` +
            `<text x="${W-95}" y="${H-6}" fill="#8fa2b8" font-size="11">${(maxX/1e6).toFixed(1)}M tok</text>`;
  for (const [name, r] of Object.entries(runs)) {
    const pts = (r.points || []).filter(p => isFinite(p.train_ce));
    if (!pts.length) continue;
    const col = COLORS[name] || "#a78bfa";
    const d = pts.map((p, i) => `${i===0?'M':'L'}${sx(p.tokens).toFixed(1)},${sy(p.train_ce).toFixed(1)}`).join(" ");
    out += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2" opacity="0.55"/>`;
    for (const p of pts) {
      if (p.val_ce) {
        out += `<circle cx="${sx(p.tokens).toFixed(1)}" cy="${sy(p.val_ce).toFixed(1)}" r="4.2" fill="${col}" stroke="#090d12" stroke-width="1.2"/>`;
      }
    }
  }
  svg.innerHTML = out;
}

function renderBench(bench) {
  const el = document.getElementById("benchBox");
  if (!bench || !bench.workloads) return;
  let html = "";
  for (const [wname, arms] of Object.entries(bench.workloads)) {
    html += `<div style="margin-top:10px;font-weight:700;color:#4ade80">${wname}</div>`;
    html += `<table><thead><tr><th>Arm</th><th class="num">Params</th><th class="num">FFN Act</th><th class="num">FFN MF/tok</th><th class="num">Tok/s</th><th class="num">vs Trf</th><th class="num">vs v1.3</th><th class="num">VRAM</th></tr></thead><tbody>`;
    for (const [an, a] of Object.entries(arms)) {
      const cls = CLS[an] || (an.includes("v2") ? "c-v2s" : "");
      html += `<tr><td class="${cls}">${an}</td><td class="num">${(a.params/1e6).toFixed(2)}M</td><td class="num">${(a.actual_ffn_active_rate*100).toFixed(0)}%</td><td class="num">${a.ffn_mflops_per_tok_fwd}</td><td class="num"><b>${Math.round(a.tok_per_sec).toLocaleString()}</b></td><td class="num">${a.vs_trf_ratio}x</td><td class="num">${a.vs_v13_ratio}x</td><td class="num">${a.peak_vram_gb} GB</td></tr>`;
    }
    html += `</tbody></table>`;
  }
  el.innerHTML = html;
}

async function poll() {
  try {
    const res = await fetch("/api/state");
    const d = await res.json();
    document.getElementById("metaLine").textContent = `Pod: ${d.pod_id} · Updated: ${d.utc} · Rate: $${d.rate_hr}/hr · Live Elapsed: ${d.elapsed_min} min (~$${d.est_cost})`;
    document.getElementById("gpuName").textContent = d.gpu.name || "—";
    document.getElementById("gpuTemp").textContent = `${d.gpu.temp || 0}°C · ${d.gpu.power || 0} W`;
    document.getElementById("gpuUtil").textContent = `${d.gpu.util || 0}%`;
    document.getElementById("gpuVram").textContent = `${d.gpu.mem_used || 0} / ${d.gpu.mem_total || 0} GB VRAM`;

    if (d.active) {
      document.getElementById("actSpeed").textContent = `${Math.round(d.active.tok_s).toLocaleString()} tok/s`;
      document.getElementById("actDetail").textContent = `${d.active.arm} · step ${d.active.step} (${(d.active.tokens/1e6).toFixed(2)}M tok)`;
      document.getElementById("actMeta").textContent = `${(d.active.ffn_act*100).toFixed(1)}% FFN · ${d.active.best_val ? d.active.best_val.toFixed(4) : d.active.train_ce.toFixed(4)}`;
      document.getElementById("actCost").textContent = `Train CE: ${d.active.train_ce.toFixed(4)} · Best Val: ${d.active.best_val ? d.active.best_val.toFixed(4) : '—'}`;
    }

    renderChart(d.runs || {});
    const tb = document.querySelector("#raceTable tbody");
    const keys = Object.keys(d.runs || {});
    if (keys.length) {
      tb.innerHTML = keys.map(k => {
        const r = d.runs[k];
        const bv = r.best_val ? `${r.best_val.toFixed(4)} (${Math.exp(r.best_val).toFixed(1)})` : "—";
        return `<tr><td class="${CLS[k]||''}">${k}</td><td class="num">${r.params?(r.params/1e6).toFixed(2)+'M':'—'}</td><td class="num">${(r.tokens/1e6).toFixed(2)}M</td><td class="num">${(r.ffn_act*100).toFixed(1)}%</td><td class="num">${r.train_ce.toFixed(4)}</td><td class="num"><b>${bv}</b></td><td class="num">${Math.round(r.tok_s).toLocaleString()}</td><td class="num">${r.status}</td></tr>`;
      }).join("");
    }

    if (d.interp) {
      document.getElementById("tokCard").style.display = "block";
      const ti = d.interp;
      document.getElementById("tokStats").textContent =
        `Pearson r(NLL, FFN_act) = ${ti.pearson_nll_vs_ffn_act} | Top-20% Hard Tokens: ${(ti.top20_hard_tokens_ffn_rate*100).toFixed(1)}% vs Bottom-20% Easy: ${(ti.bottom20_easy_tokens_ffn_rate*100).toFixed(1)}% (+${ti.hard_minus_easy_pp} pp) | Categories: ${JSON.stringify(ti.category_ffn_active_rates)}`;
      document.getElementById("tokWrap").innerHTML = (ti.sample_paragraph_96tok || []).map(x => {
        const a = x.ffn_frac;
        const bg = `rgba(74, 222, 128, ${(a * 0.55).toFixed(2)})`;
        const col = a > 0.45 ? "#ffffff" : "#8fa2b8";
        const safe = x.tok.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/\n/g,"↵");
        return `<span class="tok" style="background:${bg};color:${col}" title="FFN=${(a*100).toFixed(0)}% | NLL=${x.nll}">${safe}</span>`;
      }).join("");
    }

    renderBench(d.bench);
  } catch (e) { console.error(e); }
}
poll();
setInterval(poll, 3000);
</script>
</body>
</html>
"""


def get_gpu():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            text=True, timeout=3,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "util": int(float(parts[1])),
            "mem_used": round(float(parts[2]) / 1024.0, 2),
            "mem_total": round(float(parts[3]) / 1024.0, 2),
            "temp": int(float(parts[4])),
            "power": round(float(parts[5]), 1),
        }
    except Exception:
        return {}


def build_state(res_dir: Path, start_t: float, rate_hr: float):
    runs = {}
    interp = None
    active = None
    # Load live JSONL curves if present
    for jf in sorted(res_dir.glob("*_live.jsonl")):
        arm = jf.name.replace("_live.jsonl", "")
        pts = []
        best_v = None
        for line in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                p = json.loads(line)
                pts.append(p)
                if p.get("val_ce") is not None:
                    best_v = p["val_ce"] if best_v is None else min(best_v, p["val_ce"])
            except Exception:
                pass
        if pts:
            last = pts[-1]
            runs[arm] = {
                "params": last.get("params", 0),
                "step": last.get("step", 0),
                "tokens": last.get("tokens", 0),
                "train_ce": last.get("train_ce", 0.0),
                "best_val": best_v,
                "tok_s": last.get("tok_s", 0.0),
                "ffn_act": last.get("ffn_act", 1.0),
                "status": "running",
                "points": pts[-200:],
            }
            active = {"arm": arm, **runs[arm]}

    # Merge completed summary JSON if present
    sum_p = res_dir / "exp_p13_v2_race_summary.json"
    if sum_p.exists():
        try:
            sd = json.loads(sum_p.read_text(encoding="utf-8"))
            for arm, info in sd.get("arms", {}).items():
                runs[arm] = {
                    "params": info.get("params", 0),
                    "step": info["curve"][-1]["step"] if info.get("curve") else 0,
                    "tokens": info["curve"][-1]["tokens"] if info.get("curve") else 0,
                    "train_ce": info["curve"][-1]["train_ce"] if info.get("curve") else 0.0,
                    "best_val": info.get("best_val_ce"),
                    "tok_s": info.get("median_tok_per_sec", 0.0),
                    "ffn_act": info.get("final_ffn_active_rate", 1.0),
                    "status": "completed",
                    "points": info.get("curve", []),
                }
                if "token_interpretability" in info:
                    interp = info["token_interpretability"]
        except Exception:
            pass

    bench = None
    bp = res_dir / "v2_speed_bench.json"
    if bp.exists():
        try:
            bench = json.loads(bp.read_text(encoding="utf-8"))
        except Exception:
            pass

    el_min = (time.time() - start_t) / 60.0
    return {
        "pod_id": os.environ.get("RUNPOD_POD_ID", "local"),
        "utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "rate_hr": rate_hr,
        "elapsed_min": round(el_min, 1),
        "est_cost": round((el_min / 60.0) * rate_hr, 3),
        "gpu": get_gpu(),
        "active": active,
        "runs": runs,
        "interp": interp,
        "bench": bench,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8888)
    ap.add_argument("--res-dir", type=str, default="/root/cytocortex/results/exp_p13_v2_metabolic")
    ap.add_argument("--rate-hr", type=float, default=0.89)
    args = ap.parse_args()
    res_dir = Path(args.res_dir)
    start_t = time.time()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/api/state"):
                body = json.dumps(build_state(res_dir, start_t, args.rate_hr)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            else:
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)

    print(f"[V2 DASHBOARD] Listening on 0.0.0.0:{args.port} (res_dir={res_dir})", flush=True)
    http.server.ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
