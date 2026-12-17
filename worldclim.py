"""Acquire the official BIO archive locally. No grids are stored in the repository."""
import hashlib
import json
from http.client import HTTPException
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
RECORD = ROOT / "Data_S1/sources/WORLDCLIM_ALL19_COMPARISON.json"
URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_30s_bio.zip"
SIZE = 10401038857
CHUNK = 32 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def expected():
    doc = json.loads(RECORD.read_text(encoding="utf-8-sig"))
    names = {r["reference_member"]: r["reference_sha256"] for r in doc["variables"]}
    require(doc["official_url"] == URL and set(names) == {f"wc2.1_30s_bio_{i}.tif" for i in range(1,20)},
            "WorldClim source register mismatch")
    return names


def download(path):
    """Resume an interrupted acquisition without downloading earlier chunks again."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.stat().st_size == SIZE, "Unexpected archive size. Check the local ZIP or use --bio-dir.")
        return
    part = path.with_suffix(".zip.part")
    start = part.stat().st_size if part.exists() else 0
    require(0 <= start <= SIZE, "Unexpected partial download length")
    require(shutil.disk_usage(path.parent).free > SIZE - start, "Insufficient space for the WorldClim ZIP")
    print("WorldClim 2.1, 1970–2000. https://www.worldclim.org/about.html", flush=True)
    while start < SIZE:
        end = min(start + CHUNK, SIZE) - 1
        for attempt in range(5):
            try:
                headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
                with urlopen(Request(URL, headers=headers), timeout=120) as response:
                    require(response.status == 206 and response.headers.get("Content-Range") ==
                            f"bytes {start}-{end}/{SIZE}", "Unexpected response. Supply unmodified files with --bio-dir.")
                    data = response.read(end-start+1)
                    if len(data) != end-start+1:
                        raise OSError("Incomplete range")
                break
            except (OSError, EOFError, HTTPException) as exc:
                if attempt == 4:
                    raise RuntimeError("Download interrupted. Repeat this command to resume or provide --bio-dir.") from exc
                print(f"Retrying WorldClim at byte {start} ({attempt+1}/4): {exc}", flush=True)
                time.sleep(2 ** attempt)
        with part.open("ab") as f:
            require(f.tell() == start, "Another process is using this download directory")
            f.write(data)
        start = end + 1
        print(f"WorldClim download {100*start/SIZE:.1f}%", flush=True)
    part.replace(path)


def extract(archive, folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as src:
        names = src.namelist()
        for name in files:
            require(names.count(name) == 1 and Path(name).name == name, "Invalid archive member: " + name)
        need = sum(src.getinfo(name).file_size for name in files if not (folder/name).exists())
        require(need < shutil.disk_usage(folder).free, f"Extraction needs {need/1e9:.1f} GB of free space")
        for name, ref in files.items():
            target = folder/name
            if target.exists():
                require(digest(target) == ref, "Cached raster differs: " + name)
                continue
            tmp = target.with_suffix(".tif.part")
            print("Unpacking and verifying", name, flush=True)
            h = hashlib.sha256()
            with src.open(name) as inp, tmp.open("wb") as out:
                while block := inp.read(4 * 1024 * 1024):
                    h.update(block)
                    out.write(block)
            require(h.hexdigest() == ref, "WorldClim member differs from study version: " + name)
            tmp.replace(target)
    return folder


def obtain(cache, supplied=None):
    if supplied and supplied.is_dir():
        files = expected()
        for i in range(1,20):
            options = [supplied/n for n in (f"bio{i}.tif", f"wc2.1_30s_bio_{i}.tif")]
            require(sum(p.is_file() for p in options) == 1, f"Expected exactly one grid for BIO{i} in {supplied}")
            grid = next(p for p in options if p.is_file())
            require(digest(grid) == files[f"wc2.1_30s_bio_{i}.tif"], f"Unexpected grid for BIO{i}")
        return supplied
    files = expected()
    folder = cache/"bio"
    if supplied:
        require(supplied.is_file(), "Missing WorldClim input: " + str(supplied))
        return extract(supplied,folder,files)
    if all((folder/k).is_file() for k in files):
        for k, ref in files.items():
            require(digest(folder/k) == ref, "Invalid cached grid: " + k)
        return folder
    archive = cache/"wc2.1_30s_bio.zip"
    download(archive)
    return extract(archive,folder,files)
