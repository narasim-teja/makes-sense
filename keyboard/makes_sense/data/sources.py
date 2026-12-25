"""Pinned public text sources: what each is, its license, and a cached, checksummed download.

Every file is fetched at a fixed revision. The first download records its sha256 in the cache's `sums.json`;
later runs refuse a file whose bytes differ, so a benchmark built twice is built from the same text.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

CACHE = Path(os.environ.get("MAKES_SENSE_CACHE", Path.home() / ".cache" / "makes_sense"))

OASST2_REVISION = "179dd21fc55192153d94adb0e0ce8f69e222bf75"
COMMITPACKFT_REVISION = "fc56fe33c030c6daa414c2b112c932b8eed085e6"
MHS_REVISION = "5468f6e118396646b02a2f691e771f6b6d9502ea"
NEMOTRON_PII_REVISION = "b70ffaf5ff39e079776134c5bf4381f00a9fd1ed"
WILDCHAT_REVISION = "f12f35c1a0a6084770f68fa40a6167d36b1984e1"
WILDCHAT_SHARDS = (0, 1)  # of 14; about 120k conversations, far more typed English than training needs
GUARD_POOL_SHARD = 2  # of 14; read only for the on-device guard's unlabelled pool (data/guard_pool.py)
MORE_TEXT_SHARDS = (3, 4, 5, 6, 7, 8)  # of 14; read only for the larger students' extra lines (student/more_lines.py)
PROBE_SHARDS = (9, 10, 11, 12, 13)  # of 14; read only for the White Circle probe contexts (eval/probe.py)
CIVIL_COMMENTS_REVISION = "f2970eb3a55777454c94069077cc8d9b5866312d"
GRETEL_REVISION = "e06eb1499ca8d54470f085021cd8e54f9efac7fd"
PROSE_LANGS = ("markdown", "text", "restructuredtext", "asciidoc")  # files whose edits are mostly prose
CODE_LANGS = ("python", "javascript", "java", "go", "typescript", "rust")  # only their comment lines are read
COMMIT_LANGS = PROSE_LANGS + CODE_LANGS


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    license: str
    cite: str


def _hub(repo: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


SOURCES = {
    "oasst2": Source(
        "oasst2",
        _hub("OpenAssistant/oasst2", OASST2_REVISION, "2023-11-05_oasst2_ready.messages.jsonl.gz"),
        "Apache-2.0",
        f"OpenAssistant/oasst2 @ {OASST2_REVISION}, the prompter messages in English",
    ),
    **{
        f"commitpackft-{lang}": Source(
            f"commitpackft-{lang}",
            _hub("bigcode/commitpackft", COMMITPACKFT_REVISION, f"data/{lang}/data.jsonl"),
            "per repository: only rows under a permissive license are used (see PERMISSIVE)",
            f"bigcode/commitpackft @ {COMMITPACKFT_REVISION}, data/{lang}",
        )
        for lang in COMMIT_LANGS
    },
    "measuring-hate-speech": Source(
        "measuring-hate-speech",
        _hub("ucberkeley-dlab/measuring-hate-speech", MHS_REVISION, "measuring-hate-speech.parquet"),
        "CC-BY-4.0",
        f"ucberkeley-dlab/measuring-hate-speech @ {MHS_REVISION} (Kennedy et al., 2020)",
    ),
    "nemotron-pii-test": Source(
        "nemotron-pii-test",
        _hub("nvidia/Nemotron-PII", NEMOTRON_PII_REVISION, "data/test-00000-of-00001.parquet"),
        "CC-BY-4.0",
        f"nvidia/Nemotron-PII @ {NEMOTRON_PII_REVISION}, test split (synthetic documents)",
    ),
    # Training sources below: none of them is read by the eval build.
    **{
        f"wildchat-{shard:02d}": Source(
            f"wildchat-{shard:02d}",
            _hub("allenai/WildChat-1M", WILDCHAT_REVISION, f"data/train-{shard:05d}-of-00014.parquet"),
            "ODC-BY",
            f"allenai/WildChat-1M @ {WILDCHAT_REVISION}, shard {shard} of 14, English user turns (Zhao et al., 2024)",
        )
        for shard in (*WILDCHAT_SHARDS, GUARD_POOL_SHARD, *MORE_TEXT_SHARDS, *PROBE_SHARDS)
    },
    "civil-comments": Source(
        "civil-comments",
        _hub("google/civil_comments", CIVIL_COMMENTS_REVISION, "data/train-00000-of-00002.parquet"),
        "CC0-1.0",
        f"google/civil_comments @ {CIVIL_COMMENTS_REVISION}, first train shard (Borkan et al., 2019)",
    ),
    "civil-comments-2": Source(  # read only for the White Circle probe contexts (eval/probe.py)
        "civil-comments-2",
        _hub("google/civil_comments", CIVIL_COMMENTS_REVISION, "data/train-00001-of-00002.parquet"),
        "CC0-1.0",
        f"google/civil_comments @ {CIVIL_COMMENTS_REVISION}, second train shard (Borkan et al., 2019)",
    ),
    "gretel-pii-train": Source(
        "gretel-pii-train",
        _hub("gretelai/gretel-pii-masking-en-v1", GRETEL_REVISION, "data/train-00000-of-00001.parquet"),
        "Apache-2.0",
        f"gretelai/gretel-pii-masking-en-v1 @ {GRETEL_REVISION}, train split (synthetic documents)",
    ),
    "gretel-pii-test": Source(  # read only for the White Circle probe contexts (eval/probe.py)
        "gretel-pii-test",
        _hub("gretelai/gretel-pii-masking-en-v1", GRETEL_REVISION, "data/test-00000-of-00001.parquet"),
        "Apache-2.0",
        f"gretelai/gretel-pii-masking-en-v1 @ {GRETEL_REVISION}, test split (synthetic documents)",
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_url(url: str, path: Path, cache: Path = CACHE) -> Path:
    """`path`, downloaded once from `url`, whole or not at all, and checked against its sha256 recorded in `cache`."""
    sums_path = cache / "sums.json"
    sums = json.loads(sums_path.read_text()) if sums_path.exists() else {}
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".partial")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    digest = _sha256(path)
    if sums.setdefault(url, digest) != digest:
        raise RuntimeError(f"{path} does not match the sha256 first recorded for {url}; delete it to refetch")
    sums_path.write_text(json.dumps(sums, indent=2, sort_keys=True) + "\n")
    return path


def fetch(name: str, cache: Path = CACHE) -> Path:
    """The local copy of source `name` (fetch_url)."""
    url = SOURCES[name].url
    return fetch_url(url, cache / name / url.rsplit("/", 1)[-1], cache)


def checksums(cache: Path = CACHE) -> dict[str, str]:
    """The sha256 of every source file downloaded so far, by URL."""
    sums_path = cache / "sums.json"
    return json.loads(sums_path.read_text()) if sums_path.exists() else {}


def provenance(names: Iterable[str], cache: Path = CACHE) -> list[dict]:
    """What a built file says of each source it was made from: name, URL, license, citation and sha256."""
    sums = checksums(cache)
    return [{**asdict(SOURCES[name]), "sha256": sums.get(SOURCES[name].url)} for name in names]
