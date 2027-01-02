"""Strict, continuing gate. Each exact Rust test must report 1/0/0.
All nonignored CUDA-build unit tests run, plus CUDA-specific ignored tests.
CPU/CUDA inventories and explicit names prevent disappearing regressions.
"""
import contextlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

import serving
import signatures

ROOT = Path(__file__).resolve().parents[2]
LOGS = Path(os.environ.get("RLLM19_LOG_DIR", tempfile.mkdtemp(prefix="rllm-v19-"))).resolve()
LOGS.mkdir(parents=True, exist_ok=True)
LIST_ONLY = os.environ.get("LIST_ONLY") == "1"
PARITY = ["runner::tests::" + name + "_cuda_checkpoint" for name in (
    "qwen3_yarn", "qwen25_yarn", "qwen3_yarn_gguf", "qwen25_gguf", "deepseek_v2_gguf", "deepseek_v3_gguf"
)] + ["gguf_loader::tests::cuda_matmul_ignores_memory_past_the_last_row"]
WORKER = "worker::cuda_graph_lifecycle_tests::"
NEW = {"rllm_worker": [WORKER + "v19::paged_logits_batch_split_and_attention_diagnostics",
                        WORKER + "v19::graph_decode_cache_formats_and_boundaries",
                        WORKER + "cuda_graph_decode_matches_eager_paged_logits_and_lifecycle",
                        "model_runner::tests::cuda_graph_capture_and_replay_on_non_default_stream",
                        "model_runner::tests::cuda_pageable_host_copies_have_completion_guards",
                        "model_runner::tests::cuda_small_uploads_do_not_wait_and_keep_their_source",
                        "model_runner::tests::cuda_buffers_used_in_a_capture_drop_without_errors"],
       "rllm_model": ["paged_read::tests::mixed_batches_match_a_direct_computation", *PARITY]}
DIRECTORIES = ["RLLM17_MODEL_DIR", "RLLM19_8B_MODEL", "RLLM16_QWEN_AWQ", "RLLM16_QWEN_GPTQ",
               "RLLM16_TINYLLAMA_AWQ", "RLLM16_TINYLLAMA_GPTQ", "RLLM19_QWEN3_YARN", "RLLM19_QWEN25_YARN"]
FILES = ["RLLM19_DEEPSEEK_GGUF", "RLLM19_QWEN25_GGUF", "RLLM19_QWEN3_YARN_GGUF",
         "RLLM19_DEEPSEEK_V2_GGUF", "RLLM19_DEEPSEEK_V3_GGUF", "RLLM19_CALIBRATION_TOKENS"]
rows = []
CUDA_IGNORED = {}


def command(args, log):
    print("COMMAND:", *args, file=log, flush=True)
    return subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False).returncode


def step(name, action):
    path = LOGS / f"{name}.log"
    print(f"RUN {name}: {path}", flush=True)
    try:
        with path.open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            code = action(log)
            if code:
                raise RuntimeError(f"exit {code}")
        status = "PASS"
    except Exception as error:
        with path.open("a") as log:
            print(f"FAIL: {error}", file=log)
        status = "FAIL"
    rows.append((name,status,path))
    print(status, name, flush=True)
    return status == "PASS"


def inventory(cuda, log):
    args = ["cargo","test","--workspace","--lib","--no-run","--message-format=json"]
    if cuda:
        args += ["--features","cuda"]
    path = LOGS / ("cuda-artifacts.jsonl" if cuda else "cpu-artifacts.jsonl")
    env = dict(os.environ)
    if not cuda:
        env.pop("RLLM_REQUIRE_CUDA", None)
    with path.open("w") as output:
        code = subprocess.run(args, stdout=output, stderr=log, env=env, check=False).returncode
    assert code == 0, f"{' '.join(args)} exited {code}"
    result = {}
    for line in path.read_text().splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if item.get("reason") != "compiler-artifact" or not item.get("executable"):
            continue
        name, exe = item["target"]["name"],item["executable"]
        listing = subprocess.run([exe,"--list"],capture_output=True,text=True,check=True).stdout
        (LOGS / f"{name}.{'cuda' if cuda else 'cpu'}.list").write_text(listing)
        tests = {line[:-6] for line in listing.splitlines() if line.endswith(": test")}
        result[name] = (exe,tests)
        if cuda:
            ignored = subprocess.run([exe,"--ignored","--list"],capture_output=True,text=True,check=True).stdout
            CUDA_IGNORED[name] = {line[:-6] for line in ignored.splitlines() if line.endswith(": test")}
    assert result, "empty libtest inventory"
    return result


def exact(exe, name, log):
    path = LOGS / (name.replace("::","_") + ".test.log")
    with path.open("w") as output:
        code = command([exe,"--include-ignored","--exact",name,"--test-threads=1","--nocapture"],output)
    text = path.read_text(errors="replace")
    print(name, code, path, file=log)
    assert code == 0 and re.search(r"test result: ok\. 1 passed; 0 failed; 0 ignored;",text), path
    # Test names may contain "skipped"; silent skips print "skipping ...".
    assert not re.search(r"\bskipping\b", text, re.I), f"silent skip: {path}"


def main():
    if not LIST_ONLY:
        try:
            gpu = subprocess.run(["nvidia-smi","-i","0","--query-gpu=name","--format=csv,noheader"],
                                 capture_output=True,text=True,check=True)
            assert gpu.stdout.strip()
        except (OSError,subprocess.SubprocessError,AssertionError):
            message = "NOT RUN: no NVIDIA GPU 0 available. Use LIST_ONLY=1 to compile and check names."
            print(message,file=sys.stderr)
            (LOGS / "preflight.log").write_text(message + "\n")
            for name in ["cuda-build", "cuda-clippy", "cuda-unit-tests", "v16", "v17", "parity", "regressions",
                         "smoke", "long", "needle", "text", "speed"]:
                rows.append((name, "NOT RUN", LOGS / "preflight.log"))
            return 1
        missing = [key for key in DIRECTORIES if not os.environ.get(key) or
                   not (Path(os.environ[key])/"config.json").is_file() or
                   not list(Path(os.environ[key]).glob("*.safetensors"))]
        missing += [key for key in FILES if not os.environ.get(key) or not Path(os.environ[key]).is_file()]
        if missing:
            print("NOT RUN: missing/invalid local model paths: " + ", ".join(missing),file=sys.stderr)
            return 1
        tokens = json.loads(Path(os.environ["RLLM19_CALIBRATION_TOKENS"]).read_text())
        assert tokens and all(isinstance(t,int) and t >= 0 for t in tokens), "invalid calibration IDs"
    step("ffi-signatures",lambda log: signatures.check())
    step("cuda-build",lambda log: command(["cargo","build","--workspace","--features","cuda"],log))
    step("cuda-clippy",lambda log: command(["cargo","clippy","--workspace","--all-targets","--features","cuda","--","-D","warnings"],log))
    inventories = {}
    def collect(log):
        inventories["cpu"] = inventory(False,log)
        inventories["cuda"] = inventory(True,log)
        for crate,names in NEW.items():
            for name in names:
                assert name in inventories["cuda"][crate][1], f"missing expected test: {crate} {name}"
        print(f"{sum(map(len,NEW.values()))} explicit test names found",file=log)
    listed = step("test-inventory",collect)
    step("v16",lambda log: command(["bash","scripts/verify_v16_gpu.sh"],log))
    if LIST_ONLY:
        for name in ["cuda-unit-tests","v17","parity","regressions","smoke","long","needle","text","speed"]:
            rows.append((name,"NOT RUN",LOGS / "test-inventory.log"))
        print("LIST_ONLY: compile/name checks only; GPU tests NOT RUN.")
        return int(any(status == "FAIL" for _,status,_ in rows))
    step("v17",lambda log: command(["bash","scripts/verify_v17_gpu.sh"],log))
    results = {}
    def run_tests(log, selection):
        failures = []
        for crate,names in selection.items():
            for name in sorted(names):
                # Steps share tests; run each once and report it in every step.
                if name not in results:
                    try:
                        exact(inventories["cuda"][crate][0],name,log)
                        results[name] = None
                    except Exception as error:
                        results[name] = f"{name}: {error}"
                print(name, results[name] or "passed", file=log, flush=True)
                if results[name]:
                    failures.append(results[name])
        assert not failures, "\n".join(failures)
    if listed:
        selection = {}
        for crate,(_,tests) in inventories["cuda"].items():
            cpu_tests = inventories["cpu"].get(crate,(None,set()))[1]
            ignored = CUDA_IGNORED[crate]
            selection[crate] = (tests - ignored) | (ignored - cpu_tests) | {
                name for name in ignored if "cuda" in name
            }
        # The existing opt-in smoke test is compiled in both inventories.
        os.environ["RLLM_QWEN_GGUF"] = os.environ["RLLM19_QWEN25_GGUF"]
        assert sum(map(len,selection.values())) > 0, "no CUDA-only tests found"
        step("cuda-unit-tests",lambda log: run_tests(log,selection))
        step("parity",lambda log: run_tests(log,{"rllm_model":PARITY}))
        step("regressions",lambda log: run_tests(log,NEW))
    else:
        for name in ["cuda-unit-tests","parity","regressions"]:
            rows.append((name,"NOT RUN",LOGS / "test-inventory.log"))
    built = step("serving-release-build", lambda log: command(
        ["cargo", "build", "--release", "--features", "cuda"], log))
    target = Path(os.environ.get("CARGO_TARGET_DIR",ROOT / "target"))
    binary = target / "release" / "rllm"
    for kind in ["smoke","long","needle","speed"]:
        if built:
            step(kind,lambda log,kind=kind: serving.check(kind,binary,LOGS))
        else:
            rows.append((kind,"NOT RUN",LOGS / "serving-release-build.log"))
    for mode in [("f16",False),("fp8_e4m3",False),("fp8_e5m2",False),("int8",False),("f16",True),("int8",True)]:
        name = f"text-{mode[0]}-graph-{mode[1]}"
        if built:
            step(name,lambda log,mode=mode: serving.check("text",binary,LOGS,mode))
        else:
            rows.append((name,"NOT RUN",LOGS / "serving-release-build.log"))
    return int(any(status != "PASS" for _,status,_ in rows))


def interrupt(_signal,_frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM,interrupt)
    exit_code = 1
    try:
        exit_code = main()
    except KeyboardInterrupt:
        print("NOT RUN: interrupted; owned server cleanup executed",file=sys.stderr)
    finally:
        print("\nSTEP | STATUS | LOG")
        for name,status,path in rows:
            print(f"{name} | {status} | {path}")
        print(f"Logs: {LOGS}")
    sys.exit(exit_code)
