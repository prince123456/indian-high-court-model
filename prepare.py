"""Download selected AWS archives, extract selectable text, and keep one order per CNR."""
import argparse
import hashlib
import json
import re
import subprocess
import tarfile
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = "https://indian-high-court-judgments.s3.ap-south-1.amazonaws.com"
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))


def archive(url, path, size):
    if not path.exists() or path.stat().st_size != size:
        tmp = path.with_suffix(".partial")
        with session.get(url, stream=True, timeout=90) as res, tmp.open("wb") as out:
            res.raise_for_status()
            for block in res.iter_content(1024 * 1024):
                out.write(block)
        if tmp.stat().st_size != size:
            raise IOError(f"Incomplete archive {url}. Retry preparation.")
        tmp.replace(path)
    return path


def prepare(years, court, bench, cache, max_mb):
    cache.mkdir(exist_ok=True, parents=True)
    seen, hashes, rows, sources = set(), set(), [], {}
    counts = Counter()
    for year in sorted(set(years), reverse=True):
        prefix = f"year={year}/court={court}/bench={bench}"
        base = f"{ROOT}/data/tar/{prefix}"
        response = session.get(base + "/data.index.json", timeout=60)
        response.raise_for_status()
        for part in response.json()["parts"]:
            url = base + "/" + part["name"]
            if sum(sources.values()) + part["size"] > max_mb * 1000000:
                raise ValueError("Archive budget exceeded. Reduce years or raise --max-mb.")
            sources[url] = part["size"]
            path = archive(url, cache / hashlib.sha256(url.encode()).hexdigest(), part["size"])
            with tarfile.open(path) as tar:
                for member in tar:
                    name = Path(member.name).name
                    if not member.isfile() or not name.lower().endswith(".pdf"):
                        continue
                    counts["pdfs"] += 1
                    cnr = name.split("_")[0].upper()
                    if cnr in seen or member.size > 30000000:
                        counts["duplicate_case_or_oversize"] += 1
                        continue
                    try:
                        result = subprocess.run(["pdftotext", "-enc", "UTF-8", "-", "-"],
                            input=tar.extractfile(member).read(), capture_output=True,
                            check=True, timeout=30)
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                        counts["failed"] += 1
                        continue
                    body = " ".join(result.stdout.decode(errors="replace").split())
                    tokens = re.findall("[a-z]{3,}", body.lower())
                    digest = hashlib.sha256(" ".join(tokens).encode()).hexdigest()
                    if len(tokens) < 120 or digest in hashes:
                        counts["short_or_duplicate"] += 1
                        continue
                    hashes.add(digest)
                    seen.add(cnr)
                    rows.append(dict(cnr=cnr, year=year, body=body,
                        url=f"{ROOT}/data/pdf/{prefix}/{quote(name)}"))
            print(year, len(rows), "usable cases so far", flush=True)
    (cache / "cases.json").write_text(json.dumps(rows))
    (cache / "sources.json").write_text(json.dumps(dict(archives=sources, counts=counts), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    parser.add_argument("--court", default="11_24")
    parser.add_argument("--bench", default="sikkimhc_pg")
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--max-mb", type=int, default=500)
    prepare(**vars(parser.parse_args()))
