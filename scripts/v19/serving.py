"""Serving checks adapted from the prior needle.py, tie.py and conc3.py.
Only the Popen child is stopped; no process-name or port-based killing.
"""
import concurrent.futures as cf
import contextlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import time
import urllib.request


def post(port, model, prompt, count=12):
    start = time.perf_counter()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        json.dumps(dict(model=model, prompt=prompt, max_tokens=count, temperature=0)).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        data = json.load(response)
    assert "error" not in data, data
    return (data["choices"][0]["text"], time.perf_counter() - start, data["usage"])


@contextlib.contextmanager
def server(binary, model, log, dtype="f16", graph=False, long=False):
    port = int(os.environ.get("RLLM19_PORT", "8203"))
    # Refuse an occupied port before launching; never talk to somebody else's server.
    # SO_REUSEADDR only ignores closed connections of the previous server.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    args = [str(binary), "serve", model, "--host", "127.0.0.1", "--port", str(port),
            "--max-model-len", "43008" if long else "16384", "--max-num-seqs", "18",
            "--gpu-memory-utilization", "0.98" if long else "0.90", "--kv-cache-dtype", dtype]
    if dtype == "int8":
        args += ["--int8-calibration-tokens", os.environ["RLLM19_CALIBRATION_TOKENS"]]
    env = dict(os.environ)
    # Reuse the existing replay trace; no top-2 logging or production changes.
    # Apply the same filter to eager and graph runs for comparable overhead.
    env["RUST_LOG"] = "info,rllm_executor::uniproc=trace"
    env.pop("RLLM_CUDA_GRAPHS", None)
    if graph:
        env["RLLM_CUDA_GRAPHS"] = "1"
    with open(log, "w") as output:
        child = subprocess.Popen(args, stdout=output, stderr=output, env=env)
        try:
            for _ in range(600):
                assert child.poll() is None, f"server exited: {log}"
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1):
                        break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError(f"server readiness timeout: {log}")
            yield port
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    text = Path(log).read_text(errors="replace").lower()
    assert "out of memory" not in text and "cuda_error_out_of_memory" not in text, log
    if graph:
        assert "replayed captured cuda decode graph" in text, f"no serving graph replay: {log}"


def cases():
    rng = random.Random(7)
    sentences = ["The harbour office opened at nine and closed before dusk.",
                 "A committee reviewed the bridge repairs in early spring.",
                 "Farmers in the valley planted barley after the last frost.",
                 "She catalogued forty maps and returned them to the shelf.",
                 "The orchestra rehearsed twice before the winter concert.",
                 "Engineers measured the water level at every lock.",
                 "Two ferries crossed the strait despite the heavy fog.",
                 "The museum restored a painting damaged by smoke.",
                 "Rain delayed the train, so passengers read in the hall.",
                 "He repaired the clock with a spring from an older watch.",
                 "Students compared rock samples from three quarries.",
                 "The bakery on the corner sold out of rye bread by noon."]
    result = []
    for n, depth, code in [(120,.1,4827),(120,.7,9153),(300,.2,3608),(300,.5,7294),
                           (450,.05,5519),(450,.9,8362),(750,.1,2947),(750,.35,6081),
                           (750,.6,1736),(750,.85,9420)]:
        text = [rng.choice(sentences) for _ in range(n)]
        text.insert(int(n*depth), f"The secret access code for the vault is {code}.")
        result.append(("Read the following text.\n" + " ".join(text) +
                       "\nQuestion: What is the secret access code for the vault?\n"
                       "Answer: The secret access code for the vault is", str(code)))
    return result


def check(kind, binary, logs, mode=None):
    model = os.environ["RLLM17_MODEL_DIR"]
    if kind == "smoke":
        for key in ["RLLM19_DEEPSEEK_GGUF", "RLLM19_8B_MODEL"]:
            name = os.environ[key]
            if name.endswith(".gguf"):
                name = str(Path(name).parent)  # The tokenizer files sit beside it.
            with server(binary, name, logs / f"{key}.server.log") as port:
                text, _, _ = post(port, name, "Question: What is the capital of France?\nAnswer:", 32)
                print(key, repr(text), flush=True)
                assert "paris" in text.lower(), "known-answer smoke failed"
    elif kind == "long":
        with server(binary, model, logs / "long.server.log", long=True) as port:
            filler = "The sea was calm and the gulls were quiet that day. "
            reps = 2900
            for _ in range(4):
                _, _, usage = post(port, model, filler*reps, 1)
                if 37000 <= usage["prompt_tokens"] <= 39000:
                    break
                reps = round(reps*38000/usage["prompt_tokens"])
            prompts = [f"Log {i}. " + filler*reps + "The sea was" for i in range(3)]
            post(port, model, "Warm up", 1)
            alone = [post(port, model, prompt) for prompt in prompts]
            start = time.perf_counter()
            with cf.ThreadPoolExecutor(3) as pool:
                together = list(pool.map(lambda p: post(port, model, p), prompts))
            duration = time.perf_counter()-start
            serial = sum(row[1] for row in alone)
            assert all(37000 <= row[2]["prompt_tokens"] <= 39000 for row in alone+together)
            print(f"long: serial={serial:.3f}s concurrent={duration:.3f}s ratio={duration/serial:.3f}", flush=True)
            assert duration <= 1.25*serial
    elif kind in ("needle", "text"):
        needles = cases()
        short = ["The capital of France is", "Water is made of hydrogen and", "def fibonacci(n):\n",
                 "The largest planet in the solar system is", "Photosynthesis is the process by which",
                 "In 1969, humans first", "The French Revolution began in", "To sort a list in Python, you can"]
        prompts = [(p,8) for p,_ in needles] + [("Note one two three. "*(3*i+1)+p,40) for i,p in enumerate(short)]
        modes = [("int8",False)] if kind == "needle" else [(d,False) for d in ("f16","fp8_e4m3","fp8_e5m2","int8")] + [("f16",True),("int8",True)]
        if mode is not None:
            modes = [mode]
        for dtype, graph in modes:
            with server(binary, model, logs / f"{kind}-{dtype}-{graph}.server.log", dtype, graph) as port:
                alone = [post(port,model,*p) for p in prompts]
                with cf.ThreadPoolExecutor(18) as pool:
                    together = list(pool.map(lambda p: post(port,model,*p), prompts))
                scores = [sum(code in row[0] for (_,code),row in zip(needles,rows)) for rows in (alone,together)]
                different = sum(a[0] != b[0] for a,b in zip(alone,together))
                print(f"{dtype} graph={graph}: needles={scores}/10 texts_different={different}/18 (informational)", flush=True)
                if kind == "needle":
                    assert scores == [10,10]
    elif kind == "speed":
        times = []
        for graph in (False,True):
            with server(binary,model,logs / f"speed-{graph}.server.log",graph=graph) as port:
                prompt = "The sea was calm. "*250
                post(port,model,prompt,2)
                values = []
                for _ in range(3):
                    a,b = post(port,model,prompt,2),post(port,model,prompt,66)
                    tokens = b[2]["completion_tokens"]-a[2]["completion_tokens"]
                    assert tokens > 0, "too few generated tokens for timing"
                    values.append(1000*(b[1]-a[1])/tokens)
                elapsed = sorted(values)[1]
                assert elapsed > 0, "invalid timing sample"
                times.append(elapsed)
        print(f"normal={times[0]:.3f} graph={times[1]:.3f} ms/token (informational)", flush=True)
