"""Pin the public Katcher's study file and ECB cross-rate feed."""
import hashlib
import json
from pathlib import Path
import shutil
import stat
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
COMMIT = "aec9050721b66b67dfd4caf42487dcbf8f65d30c"
KATCHER_BLOB = "300ba4da48e26afbb51d8166f9ca353ccb91e5a2"
KATCHER = (
    "https://raw.githubusercontent.com/msparkDev/ConcurrentBERT-Recommender/"
    f"{COMMIT}/data/raw_data_katchers.csv"
)
ECB = (
    "https://data-api.ecb.europa.eu/service/data/EXR/D.KRW+GBP.EUR.SP00.A"
    "?startPeriod=2023-04-17&endPeriod=2023-07-18&format=csvdata"
)


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    DATA.mkdir(exist_ok=True)
    manifest = DATA / "manifest.json"
    if manifest.exists():
        for name, record in json.loads(manifest.read_text(encoding="utf-8")).items():
            assert digest(DATA / name) == record["sha256"], f"Input hash mismatch for {name}"
        print("Input hashes verified", flush=True)
        return
    records = {}
    for name, url in [("raw_data_katchers.csv", KATCHER), ("ecb_reference_fx.csv", ECB)]:
        file = DATA / name
        if not file.exists():
            partial = file.with_suffix(file.suffix + ".part")
            request = Request(url, headers={"User-Agent": "retail-gmm-external-validation"})
            with urlopen(request, timeout=55) as response, partial.open("xb") as out:
                shutil.copyfileobj(response, out)
            partial.rename(file)
        if name == "raw_data_katchers.csv":
            contents = file.read_bytes()
            actual_blob = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
            if actual_blob != KATCHER_BLOB:
                raise ValueError("Katcher's data does not match the pinned Git blob")
        else:
            with file.open(encoding="utf-8-sig") as stream:
                if not {"CURRENCY", "TIME_PERIOD", "OBS_VALUE"} <= set(stream.readline().strip().split(",")):
                    raise ValueError("Expected the ECB CSV exchange-rate feed")
        file.chmod(stat.S_IREAD)
        records[name] = {"url": url, "bytes": file.stat().st_size, "sha256": digest(file)}
        print(f"Pinned {name}, {file.stat().st_size:,} bytes", flush=True)
    manifest.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
