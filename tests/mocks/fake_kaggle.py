"""Fake Kaggle CLI for tests, accepting the real kaggle 2.2.5 argument shapes.

State lives under FAKE_KAGGLE_DIR (state.json, calls.jsonl). FAKE_KAGGLE_MODE is one of:
ok, queued_then_complete, queued_forever (QUEUED on every poll), error, flaky, no_delete, unauthorized
(auth help on stdout), error_exit, weird_status, rate_limited, server_error, denied, push_error (exit-0
"Kernel push error"),
dataset_slow (status not ready for two polls), dataset_never, dataset_race (push says invalid source
while the dataset is ready), dataset_failed, usage_error, title_conflict, slug_phantom, hang,
dataset_forbidden_first (the real 403 for the first two status polls of a new dataset, then ready),
dataset_forbidden (that 403 on every status poll), dataset_forbidden_auth (that 403 plus the CLI's
"Authentication required" line on every status poll), outdated_warning (the real upgrade warning on stdout
before every answer, as kaggle 2.2.5 prints once 2.2.6 exists).
FAKE_KAGGLE_RESULT_FACTORY="module:function" builds `kernels output`'s result.zip as
factory(dataset_dir, out_zip). FAKE_KAGGLE_USER sets the username `config view` prints.
"""

import argparse
import importlib
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SEQUENCES = {
    "ok": ["COMPLETE"],
    "status_noise": ["COMPLETE"],
    "flaky": ["COMPLETE"],
    "no_delete": ["COMPLETE"],
    "queued_then_complete": ["QUEUED", "RUNNING", "COMPLETE"],
    "queued_forever": ["QUEUED"],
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


# What Kaggle answered to `datasets status` right after creating the 60-minute dataset (2026-12-22).
FORBIDDEN_STATUS = (
    "403 Client Error: Forbidden for url: https://api.kaggle.com/v1/datasets.DatasetApiService/GetDatasetStatus"
    "\n\nYou don't have access to this resource.\nIf this is a competition, you may need to accept its rules"
    " first at\n  https://www.kaggle.com/competitions/<competition>/rules"
)
OUTDATED_WARNING = (
    "Warning: Looks like you're using an outdated `kaggle` version (installed: 2.2.5), "
    "please consider upgrading to the latest version (2.2.6)"
)


def _slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def _check_kernel_meta(meta: dict, folder: Path) -> str | None:
    if len(str(meta.get("title") or "")) < 5:
        return "Title must be at least five characters"
    code = meta.get("code_file")
    if not code:
        return "A source file must be specified in the metadata"
    if not (folder / code).is_file():
        return f"Source file not found: {folder / code}"
    if not meta.get("id"):
        return "ID or slug must be specified in the metadata"
    if meta.get("language") not in ("python", "r", "rmarkdown"):
        return "A valid language must be specified in the metadata"
    if meta.get("kernel_type") not in ("script", "notebook"):
        return "A valid kernel type must be specified in the metadata"
    return None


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
    push.add_argument("-t", "--timeout", type=int)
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


def _cmd_dataset_create(a: argparse.Namespace, state: dict, mode: str) -> int:
    folder = Path(a.path or ".").resolve()
    meta_path = folder / "dataset-metadata.json"
    if not meta_path.is_file():
        return _fail("ERROR: dataset-metadata.json not found")
    meta = json.loads(meta_path.read_text())
    if a.public or meta.get("isPrivate") is not True:
        return _fail("ERROR: fake only accepts private datasets")
    ref = str(meta.get("id", ""))
    slug = ref.split("/")[-1]
    title = str(meta.get("title", ""))
    if not 6 <= len(slug) <= 50:
        return _fail("ValueError: The dataset slug must be between 6 and 50 characters")
    if not 6 <= len(title) <= 50:
        return _fail("ValueError: The dataset title must be between 6 and 50 characters")
    if mode == "title_conflict":
        print(f'Dataset creation error: The requested title "{title}" is already in use by a dataset.')
        return 0
    if mode == "slug_phantom":
        print(f'Dataset creation error: The requested slug "{slug}" is already in use by a dataset.')
        return 0
    if ref in state["datasets"]:
        print(
            "Dataset creation error: "
            f'The requested slug "{slug}" is already in use by a dataset. Please choose another slug.'
        )
        return 0
    state["datasets"][ref] = str(folder)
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
    err = _check_kernel_meta(meta, folder)
    if err:
        return _fail(f"ValueError: {err}")
    if mode == "push_error":
        print("Kernel push error: bad metadata detail")
        return 0
    if mode == "server_error":
        return _fail("500 Server Error: Internal Server Error for url: https://www.kaggle.com/api")
    if not re.fullmatch(r"[a-z0-9-]+", meta["id"].split("/")[-1]):
        return _fail("ValueError: bad slug")
    slug = _slugify(str(meta["title"]))
    if meta["id"].split("/")[-1].lower() != slug:
        print(
            "Your kernel title does not resolve to the specified id. This may result in surprising behavior."
        )
    sources = meta.get("dataset_sources") or []
    attach_fails = mode in ("dataset_race", "dataset_slow", "dataset_never", "dataset_failed")
    invalid = [d for d in sources if d not in state["datasets"] or attach_fails]
    if invalid:
        print(f"The following are not valid dataset sources and could not be added to the kernel: {invalid}")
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
        return _fail(f"SECRETLINE internal failure for kernel '{a.kernel}' with transcript-like text")
    if mode == "rate_limited":
        _save(state)
        return _fail("429 Client Error: Too Many Requests. You have been rate limited")
    if mode == "server_error":
        _save(state)
        return _fail("500 Server Error: Internal Server Error for url: https://www.kaggle.com/api")
    if mode == "denied":
        _save(state)
        return _fail(
            "ValueError: Cannot access kernel 'x' (Permission 'kernels.get' was denied). 403 Forbidden"
        )
    kernel = state["kernels"].get(a.kernel)
    if kernel is None:
        _save(state)
        return _fail("404 Client Error: Not Found for url: https://www.kaggle.com/api")
    seq = kernel["statuses"]
    value = seq[min(kernel["polls"], len(seq) - 1)]
    kernel["polls"] += 1
    _save(state)
    if mode == "status_noise":
        print("note: push error and creation error are just words here")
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
    if mode == "hang":
        (_state_dir() / "hang.pid").write_text(str(os.getpid()))
        time.sleep(120)
        return 0
    if mode == "outdated_warning":
        print(OUTDATED_WARNING)
    if mode == "unauthorized":
        print("Authentication required to call the Kaggle API.")
        print("Recommended: log in with OAuth. No token to manage; credentials are cached locally for you.")
        return 1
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
            return _cmd_dataset_create(a, state, mode)
        if cmd == "status":
            if a.dataset not in state["datasets"]:
                return _fail("404 Client Error: Not Found for url: https://www.kaggle.com/api")
            if mode == "usage_error":
                return _fail(
                    "usage: kaggle datasets status [-h]\nkaggle datasets status: error: argument dataset", 2
                )
            if mode == "dataset_failed":
                print("failed")
                return 0
            state["ds_polls"] = state.get("ds_polls", 0) + 1
            _save(state)
            if mode == "dataset_forbidden" or (mode == "dataset_forbidden_first" and state["ds_polls"] < 3):
                return _fail(FORBIDDEN_STATUS)
            if mode == "dataset_forbidden_auth":
                return _fail(FORBIDDEN_STATUS + "\nAuthentication required to call the Kaggle API.")
            slow = mode == "dataset_never" or (mode == "dataset_slow" and state["ds_polls"] < 3)
            print("blobs_received" if slow else "ready")
            return 0
        if cmd == "delete":
            if a.dataset not in state["datasets"]:
                return _fail("404 Client Error: Not Found for url: https://www.kaggle.com/api")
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
            if a.kernel not in state["kernels"]:
                return _fail("404 Client Error: Not Found for url: https://www.kaggle.com/api")
            state["kernels"].pop(a.kernel, None)
            _save(state)
            print("Kernel deleted")
            return 0
    return _fail("usage: kaggle <group> <command>", 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
