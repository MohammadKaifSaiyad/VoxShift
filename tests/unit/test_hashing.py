import re
from pathlib import Path

from dubber.hashing import canonical_json, code_identity, input_hash, sha256_file, short


def _args(**over):  # type: ignore[no-untyped-def]
    base = {
        "stage": "INGESTING",
        "stage_version": 1,
        "inputs": {"a": "x", "b": "y"},
        "config": {"p": 1, "q": "z"},
        "code_identity": "c0de",
        "db_state": {"k": [1, 2]},
    }
    base.update(over)
    return base


def test_input_hash_is_order_independent() -> None:
    a = input_hash(**_args())
    b = input_hash(
        **_args(
            inputs={"b": "y", "a": "x"},
            config={"q": "z", "p": 1},
        )
    )
    assert a == b


def test_input_hash_changes_with_each_part() -> None:
    base = input_hash(**_args())
    variants = [
        _args(stage_version=2),
        _args(inputs={"a": "x2", "b": "y"}),
        _args(config={"p": 2, "q": "z"}),
        _args(code_identity="other"),
        _args(db_state={"k": [1, 3]}),
        _args(stage="EXTRACTING_AUDIO"),
    ]
    hashes = {input_hash(**v) for v in variants}
    assert base not in hashes
    assert len(hashes) == len(variants)


def test_short_is_12_hex() -> None:
    s = short(input_hash(**_args()))
    assert re.fullmatch(r"[0-9a-f]{12}", s)


def test_canonical_json_compact_sorted() -> None:
    assert canonical_json({"b": 1, "a": "é"}) == '{"a":"é","b":1}'.encode()


def test_sha256_file(tmp_path: Path) -> None:
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert sha256_file(p) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_code_identity_is_stable_hex() -> None:
    assert code_identity() == code_identity()
    assert re.fullmatch(r"[0-9a-f]{64}", code_identity())
