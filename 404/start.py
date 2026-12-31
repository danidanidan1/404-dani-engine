"""404 Dani engine: starts the engine with the tuned settings and opens the chat page.

    python 404/start.py                        reads 404/settings.json
    python 404/start.py --settings my.json --no-open --dry-run

Copy settings.example.json to settings.json and put your own paths in it. Only for this PC: it listens on 127.0.0.1.
"""
import argparse, json, os, socket, subprocess, sys, time, urllib.request, webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
# What each switch does: see README.md in this folder. They are ignored by the original Strata.
ENV = {
    "STRATA_PREFILL_CPU_SHARE": "auto", "STRATA_SPEC_COST": "1", "STRATA_SPEC_SHAPE": "2", "STRATA_LOOKUP_SKIP_DRAFT": "12",
    "STRATA_RTX30_Q4": "1", "STRATA_RTX30_Q4_EXACT": "1", "STRATA_PCIE_FETCH_OVERLAP": "1", "STRATA_PCIE_MIN1": "1",
    "STRATA_PCIE_OVERLAP_CTAS": "8", "STRATA_ZERO_COPY_COMBINE": "1", "STRATA_MTP_2TIER_VOCAB": "1", "STRATA_HC_Q8_FAST": "2",
    "STRATA_HC_SOA128": "1",
}


def tokens(text):
    text = str(text).lower().strip()
    n = int(text[:-1]) * 1024 if text.endswith("k") else int(text)
    if not 8192 <= n <= 262144:
        sys.exit("context must be between 8k and 256k")
    return n


def physical_cores():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out)
    except Exception:
        return max(2, (os.cpu_count() or 4) // 2)


def build(s, log):
    m = s["model"]
    need = {"engine": s["engine"], "model": os.path.join(m, "trunk40.gguf"), "pack": os.path.join(m, "pack", "native_experts.txt"),
            "mtp": os.path.join(m, "mtp", "experts.bin"), "draft_vocab": os.path.join(m, "mtp", "draft_vocab.bin"), "ple": s["ple"],
            "expert_profile": s["expert_profile"], "strata_terminal": os.path.join(s["strata_terminal"], "serve", "server.py")}
    missing = [f"  {k}: {v}" for k, v in need.items() if not os.path.isfile(v)]
    if missing:
        sys.exit("These files are missing (see 404/README.md):\n" + "\n".join(missing))
    slots = int(s.get("expert_slots") or 0)
    workers = int(s.get("workers") or 0) or max(1, physical_cores() - 1)
    n = lambda p: os.path.normpath(p)
    args = ["--pack", n(os.path.join(m, "pack")), "--native", n(need["model"]), "--native-dense-gguf", n(need["model"]), "--ple-gguf", n(s["ple"]),
            "--expert-profile", n(s["expert_profile"]), "--ple-io", "direct", "--expert-cache", str(slots or "auto"), "--kv-grow",
            "--prefill", "4096", "--kv", "int8", "--spec", "8", "--max-context", str(tokens(s["context"])), "--prompt-cache-spread",
            "--vram-reserve-mib", str(int(s["vram_reserve_mib"])), "--pool-workers", str(workers), "--adapt-every", "1", "--adapt-swaps", "192",
            "--adapt-decay", "0.92", "--lookup-max-t", "14", "--lookup-sizes", "10,14", "--conversation-cache-min-tokens", "2048"]
    return {"exe": n(s["engine"]), "args": args, "cwd": n(s["strata_terminal"]), "tokenizer": n(os.path.join(m, "pack", "tokenizer")),
            "model_name": "qwen4-35b-a3b", "arch": "qwen4exp_q4_lite", "log": log, "lib_dirs": [], "port": int(s["port"]), "drafting": "auto",
            "env": ENV, "effort": "high", "thinking": "on", "anthropic_thinking": "on_request", "qwen4_mtp": n(os.path.join(m, "mtp")),
            "qwen4_mtp_mode": "on", "qwen4_mtp_spec": 8, "gpus_asked": True, "base_family": "qwen4-35b-a3b", "host": "127.0.0.1",
            "open_browser": False}


def main():
    ap = argparse.ArgumentParser(description="Start the 404 Dani engine")
    ap.add_argument("--settings", default=os.path.join(HERE, "settings.json"))
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    ap.add_argument("--dry-run", action="store_true", help="check the files, print the settings, start nothing")
    o = ap.parse_args()
    if not os.path.isfile(o.settings):
        sys.exit("Copy 404/settings.example.json to 404/settings.json first and put your own paths in it.")
    with open(o.settings, encoding="utf-8-sig") as f:
        s = json.load(f)
    run = os.path.join(HERE, "run")
    log = os.path.join(run, "engine.log")
    cfg = build(s, log)
    if o.dry_run:
        print(json.dumps(cfg, indent=1)); return
    os.makedirs(run, exist_ok=True)
    port, url = cfg["port"], f"http://127.0.0.1:{cfg['port']}/"
    with socket.socket() as t:
        if t.connect_ex(("127.0.0.1", port)) == 0:
            sys.exit(f"Port {port} is in use. Is the engine already running? {url}")
    config = os.path.join(run, "run.json")
    with open(config, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1", STRATA_DATA_DIR=run, **ENV)
    if s.get("gpu"):
        env["CUDA_VISIBLE_DEVICES"] = str(s["gpu"])
    server = [s.get("python") or sys.executable, "-m", "serve.server", "--engine", "strata", "--config", config, "--port", str(port), "--no-api-key", "--parallel", "1"]
    with open(os.path.join(run, "server.log"), "w") as out:
        p = subprocess.Popen(server, cwd=cfg["cwd"], env=env, stdout=out, stderr=subprocess.STDOUT)
    begin = time.time()
    print("Loading the model, about a minute ...", flush=True)
    try:
        while True:
            if p.poll() is not None:
                sys.exit(f"The engine stopped while starting. Look in {log} and server.log next to it.")
            if time.time() - begin > 300:
                sys.exit(f"Not ready after 5 minutes. Look in {log}")
            try:
                name = json.load(urllib.request.urlopen(url + "v1/models", timeout=3))["data"][0]["id"]
                body = json.dumps({"model": name, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}).encode()
                urllib.request.urlopen(urllib.request.Request(url + "v1/chat/completions", data=body, headers={"Content-Type": "application/json"}), timeout=120).read()
                break
            except OSError:
                time.sleep(1)
        print(f"READY after {time.time() - begin:.0f} s: {url}   (Ctrl+C stops it)", flush=True)
        if not o.no_open:
            webbrowser.open(url)
        p.wait()
    except KeyboardInterrupt:
        pass
    finally:
        if p.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True) if os.name == "nt" else p.terminate()


if __name__ == "__main__":
    main()
