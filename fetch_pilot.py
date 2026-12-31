"""Fetch a 30-pair pilot from the paper-linked Mendeley Data v1 file listing."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
import csv, re, subprocess
from PIL import Image
base = "https://data.mendeley.com/public-files/datasets/hms3sjzt7f/files/"
def fetch(job):
    dest,key=job
    assert re.fullmatch(r"[a-f0-9-]{36}",key)
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():
        with Image.open(dest) as im: im.verify()
        return
    with NamedTemporaryFile(dir=dest.parent,delete=False) as out:
        temp=Path(out.name)
    try:
        subprocess.run(["curl","--proto","=https","--proto-redir","=https","-fLsS","--max-time","60",base+key+"/file_downloaded","-o",str(temp)],check=True)
        if temp.stat().st_size>8_000_000: raise ValueError("unexpected file size")
        with Image.open(temp) as im:
            if im.format!="PNG" or im.size!=(1224,960): raise ValueError("unexpected image format or dimensions")
            im.verify()
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
def main():
    with open("pilot-sources.csv",newline="") as f: rows=list(csv.DictReader(f))
    jobs=[]
    for r in rows:
        name=r["id"]
        if not re.fullmatch(r"[0-9]{3}_[ah]",name): raise ValueError("bad source name")
        for kind,key in [("images","image_file_id"),("masks","mask_file_id")]: jobs.append((Path("data")/kind/(name+".png"),r[key]))
    with ThreadPoolExecutor(max_workers=4) as p: list(p.map(fetch,jobs))
    print(f"Verified {len(rows)} publisher-hosted PNG pairs in ignored data/.")
if __name__=="__main__": main()
