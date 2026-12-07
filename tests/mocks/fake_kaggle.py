"""Fake Kaggle CLI for tests, accepting the real kaggle 2.2.5 argument shapes.

State lives under FAKE_KAGGLE_DIR (state.json, calls.jsonl). FAKE_KAGGLE_MODE is one of:
ok, queued_then_complete, error, flaky, no_delete, unauthorized, error_exit, weird_status.
FAKE_KAGGLE_RESULT_FACTORY="module:function" builds `kernels output`'s result.zip as
factory(dataset_dir, out_zip). FAKE_KAGGLE_USER sets the username `config view` prints.
"""

import argparse
import importlib
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SEQUENCES = {
    "ok": ["COMPLETE"],
    "flaky": ["COMPLETE"],
    "no_delete": ["COMPLETE"],
    "queued_then_complete": ["QUEUED", "RUNNING", "COMPLETE"],
    "error": ["ERROR"],
    "weird_status": ["SOMETHING_NEW"],
}


def _state_dir() -> Path:
    d = Path(os.environ["FAKE_KAGGLE_DIR"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load() -> dict:
    p = _state_dir() / "state.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"datasets": {}, "kernels": {}, "status_calls": 0}


def _save(state: dict) -> None:
    (_state_dir() / "state.json").write_text(json.dumps(state))


def _fail(msg: str, code: int = 1) -> int:
    print(msg, file=sys.stderr)
    return code


def _parser(mode: str) -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="kaggle")
    top.add_argument("--version", action="store_true")
    groups = top.add_subparsers(dest="group")
    ds = groups.add_parser("datasets").add_subparsers(dest="cmd", required=True)
    create = ds.add_parser("create")
    create.add_argument("-p", "--path")
    create.add_argument("-u", "--public", action="store_true")
    create.add_argument("-q", "--quiet", action="store_true")
    st = ds.add_parser("status")
    st.add_argument("dataset")
    st.add_argument("--format")
    ver = ds.add_parser("version")
    ver.add_argument("-m", "--message", required=True)
    ver.add_argument("-p", "--path")
    ker = groups.add_parser("kernels").add_subparsers(dest="cmd", required=True)
    push = ker.add_parser("push")
    push.add_argument("-p", "--path")
    push.add_argument("-t", "--timeout")
    push.add_argument("--accelerator")
    push.add_argument("--no-run", action="store_true")
    names = ["status", "output"] + ([] if mode == "no_delete" else ["delete"])
    for name in names:
        sp = ker.add_parser(name)
        sp.add_argument("kernel")
        if name == "output":
            sp.add_argument("-p", "--path")
            sp.add_argument("-o", "--force", action="store_true")
            sp.add_argument("-q", "--quiet", action="store_true")
        if name == "delete":
            sp.add_argument("-y", "--yes", action="store_true")
    if mode != "no_delete":
        dd = ds.add_parser("delete")
        dd.add_argument("dataset")
        dd.add_argument("-y", "--yes", action="store_true")
    cfg = groups.add_parser("config").add_subparsers(dest="cmd", required=True)
    cfg.add_parser("view")
    return top


def _cmd_dataset_create(a: argparse.Namespace, state: dict) -> int:
    folder = Path(a.path or ".").resolve()
    meta_path = folder / "dataset-metadata.json"
    if not meta_path.is_file():
        return _fail("ERROR: dataset-metadata.json not found")
    meta = json.loads(meta_path.read_text())
    if a.public or meta.get("isPrivate") is not True:
        return _fail("ERROR: fake only accepts private datasets")
    state["datasets"][meta["id"]] = str(folder)
    _save(state)
    print("Starting upload for file audio.wav")
    print("Your private Dataset is being created. Please check progress at https://www.kaggle.com/x")
    return 0


def _cmd_kernel_push(a: argparse.Namespace, state: dict, mode: str) -> int:
    folder = Path(a.path or ".").resolve()
    meta_path = folder / "kernel-metadata.json"
    if not meta_path.is_file():
        return _fail("ERROR: kernel-metadata.json not found")
    meta = json.loads(meta_path.read_text())
    state["kernels"][meta["id"]] = {
        "metadata": meta,
        "statuses": _SEQUENCES.get(mode, ["COMPLETE"]),
        "polls": 0,
        "accelerator": a.accelerator,
        "timeout": a.timeout,
    }
    _save(state)
    print(
        f"Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/{meta['id']}"
    )
    return 0


def _cmd_kernel_status(a: argparse.Namespace, state: dict, mode: str) -> int:
    state["status_calls"] += 1
    if mode == "flaky" and state["status_calls"] == 1:
        _save(state)
        return _fail("ConnectionResetError: [Errno 54] Connection reset by peer")
    if mode == "error_exit":
        _save(state)
        return _fail("SECRETLINE internal failure with transcript-like text")
    kernel = state["kernels"].get(a.kernel)
    if kernel is None:
        # Unknown kernels behave like a not-yet-pushed fake: report a default sequence.
        kernel = {"statuses": _SEQUENCES.get(mode, ["COMPLETE"]), "polls": 0}
        state["kernels"][a.kernel] = kernel
    seq = kernel["statuses"]
    value = seq[min(kernel["polls"], len(seq) - 1)]
    kernel["polls"] += 1
    _save(state)
    print(f'{a.kernel} has status "KernelWorkerStatus.{value}"')
    if value == "ERROR":
        print('Failure message: "fake failure"')
    return 0


def _cmd_kernel_output(a: argparse.Namespace, state: dict) -> int:
    kernel = state["kernels"].get(a.kernel)
    if kernel is None or "metadata" not in kernel:
        return _fail("404 Client Error: Not Found")
    dest = Path(a.path or ".")
    dest.mkdir(parents=True, exist_ok=True)
    out_zip = dest / "result.zip"
    factory_spec = os.environ.get("FAKE_KAGGLE_RESULT_FACTORY")
    if factory_spec:
        sources = kernel["metadata"].get("dataset_sources") or []
        dataset_dir = Path(state["datasets"][sources[0]])
        sys.path.insert(0, str(ROOT))
        module, _, func = factory_spec.partition(":")
        getattr(importlib.import_module(module), func)(dataset_dir, out_zip)
    else:
        with zipfile.ZipFile(out_zip, "w") as z:
            z.writestr("placeholder.txt", "fake")
    (dest / f"{a.kernel.split('/')[-1]}.log").write_text("fake log\n")
    print(f"Output file downloaded to {out_zip}")
    return 0


def main(argv: list[str]) -> int:
    mode = os.environ.get("FAKE_KAGGLE_MODE", "ok")
    with (_state_dir() / "calls.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(argv) + "\n")
    if argv == ["--version"]:
        print("Kaggle CLI 2.2.5")
        return 0
    if mode == "unauthorized":
        return _fail("401 Client Error: 401 - Unauthorized")
    a = _parser(mode).parse_args(argv)
    state = _load()
    group, cmd = a.group, getattr(a, "cmd", None)
    if group == "config":
        print("Configuration values from /fake/.kaggle")
        print(f"- username: {os.environ.get('FAKE_KAGGLE_USER', 'None')}")
        print("- auth_method: None")
        return 0
    if group == "datasets":
        if cmd == "create":
            return _cmd_dataset_create(a, state)
        if cmd == "status":
            print("ready" if a.dataset in state["datasets"] else "")
            return 0 if a.dataset in state["datasets"] else _fail("404 Not Found")
        if cmd == "delete":
            state["datasets"].pop(a.dataset, None)
            _save(state)
            print("Dataset deleted")
            return 0
        return _fail("fake: datasets version is not implemented", 2)
    if group == "kernels":
        if cmd == "push":
            return _cmd_kernel_push(a, state, mode)
        if cmd == "status":
            return _cmd_kernel_status(a, state, mode)
        if cmd == "output":
            return _cmd_kernel_output(a, state)
        if cmd == "delete":
            state["kernels"].pop(a.kernel, None)
            _save(state)
            print("Kernel deleted")
            return 0
    return _fail("usage: kaggle <group> <command>", 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
