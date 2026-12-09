"""Write colab/concert3d_gpu.ipynb: code + seat map embedded as a base64 tarball, so it runs on a fresh Colab GPU.

Cells: (1) unpack + install warp + show GPU; (2) start the pipeline detached (DX by GPU: 0.05 m on A100/H100/L4,
0.0625 m on T4); (3) serve results/ through a Cloudflare quick tunnel and print @@URL@@...@@END@@;
(4) keep-alive monitor printing @@LOG@@ lines until @@DONE@@.
"""
import base64
import io
import json
import os
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INCLUDE = ["sofia_acoustics", "scripts/concert3d.py", "scripts/gpu_pipeline.py", "data/tickets/seats_111543.json", "pyproject.toml"]


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in INCLUDE:
            tf.add(os.path.join(ROOT, p), arcname=p,
                   filter=lambda ti: None if ("__pycache__" in ti.name or "/generated/" in ti.name) else ti)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    cells = []
    md = lambda t: cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip().splitlines(True)})
    code = lambda t: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                                   "source": t.strip().splitlines(True)})
    md("# Concertgebouw 3-D seat survey on a GPU\nRuntime -> GPU, then Run all. Code and the public seat map are embedded.")
    code(f'''import base64, io, tarfile, os, subprocess, sys, json, time
os.makedirs("/content/cg", exist_ok=True); os.chdir("/content/cg")
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{bundle()}")), mode="r:gz").extractall(".")
os.makedirs("sofia_acoustics/generated", exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "warp-lang"], check=True)
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
DX = "0.0625" if "T4" in gpu else "0.05"
print("@@GPU@@" + json.dumps({{"gpu": gpu, "dx": DX}}) + "@@END@@")''')
    code('''env = dict(os.environ, DEVICE="cuda:0", DX=DX, SURF_WALL="0.01", SURF_AUDS="0.3 1.0", CG_GROUPS=os.environ.get("CG_GROUPS", ""), OUT="/content/cg/results/run")   # v3.2: impedance boundaries, audience admittance calibrated
os.makedirs("/content/cg/results/run", exist_ok=True)
subprocess.Popen(f"setsid nohup {sys.executable} scripts/gpu_pipeline.py > /content/cg/results/run/pipeline.log 2>&1 < /dev/null &",
                 shell=True, env=env)
time.sleep(60); print(open("/content/cg/results/run/pipeline.log").read()[-3000:])''')
    code('''import re
if not os.path.exists("/content/cloudflared"):
    subprocess.run("wget -q -O /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /content/cloudflared", shell=True, check=True)
subprocess.Popen("cd /content/cg/results && setsid nohup python3 -m http.server 8765 > /content/http.log 2>&1 < /dev/null &", shell=True)
url = None
for attempt in range(6):
    subprocess.run("pkill -f 'cloudflared tunnel'", shell=True)
    subprocess.Popen("setsid nohup /content/cloudflared tunnel --url http://localhost:8765 > /content/cf.log 2>&1 < /dev/null &", shell=True)
    for _ in range(30):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", open("/content/cf.log").read())
        if m: url = m.group(0); break
    if url: break
    time.sleep(20 * (attempt + 1))
print("@@URL@@" + json.dumps({"url": url}) + "@@END@@")''')
    code('''from IPython.display import clear_output
while True:
    log = open("/content/cg/results/run/pipeline.log").read()
    lines = [l for l in log.splitlines() if l.startswith("[") or l.startswith(">>") or "@@DONE@@" in l or "Error" in l or "Traceback" in l]
    clear_output(wait=True)
    print("@@LOG@@" + json.dumps({"t": time.strftime("%H:%M:%S"), "tail": lines[-6:]}) + "@@END@@")
    print(subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout)
    if "@@DONE@@" in log or "Traceback" in log:
        print(log[-4000:]); break
    time.sleep(60)''')
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    p = os.path.join(ROOT, "colab", "concert3d_gpu.ipynb")
    json.dump(nb, open(p, "w"))
    print(p, os.path.getsize(p))


if __name__ == "__main__":
    main()
