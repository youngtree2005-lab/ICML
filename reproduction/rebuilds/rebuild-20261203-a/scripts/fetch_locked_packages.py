"""Resume exact ranges from public distribution caches, accepting only the official digest."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.parse
import urllib.request

root=Path(sys.argv[1]).resolve()
kind=sys.argv[2]
folder=root/"cache"/("torch-wheels" if kind=="torch" else kind+"-wheels")
folder.mkdir(exist_ok=True)
parts=folder/"segments"
parts.mkdir(exist_ok=True)
hashfile=lambda p: file_sha(p)

def file_sha(f):
    h=hashlib.sha256()
    with f.open("rb") as hnd:
        for chunk in iter(lambda:hnd.read(4*2**20),b""):h.update(chunk)
    return h.hexdigest()

def alternatives(url):
    path=urllib.parse.urlsplit(url).path
    if urllib.parse.urlsplit(url).hostname=="files.pythonhosted.org":
        return ["https://mirrors.cloud.tencent.com/pypi"+path,"https://pypi.tuna.tsinghua.edu.cn"+path,url]
    return [url]

def fetch(job):
    ent,start,end,dest=job
    total=ent["size"]
    if dest.exists() and dest.stat().st_size==end-start+1: return
    tmp=dest.with_suffix(dest.suffix+".part")
    for attempt in range(2):
        for url in alternatives(ent["url"]):
            pos=start+(tmp.stat().st_size if tmp.exists() else 0)
            if pos==end+1: os.replace(tmp,dest);return
            try:
                request=urllib.request.Request(url,headers={"Range":f"bytes={pos}-{end}","Accept-Encoding":"identity","User-Agent":"ICML-dependency-cache"})
                with urllib.request.urlopen(request,timeout=22) as response:
                    wanted=f"bytes {pos}-{end}/{total}"
                    if response.status==206:
                        if response.headers.get("Content-Range","").lower()!=wanted: raise ValueError("incorrect Content-Range")
                    elif not (response.status==200 and pos==0 and end+1==total): raise ValueError("Range ignored")
                    with tmp.open("ab") as out:
                        for block in iter(lambda:response.read(1024*1024),b""):
                            if start+out.tell()+len(block)>end+1: raise ValueError("oversized range")
                            out.write(block)
                if tmp.stat().st_size!=end-start+1: raise OSError("short response")
                os.replace(tmp,dest);return
            except (OSError,ValueError) as exc:
                print("range retry",ent["package"],start,urllib.parse.urlsplit(url).hostname,type(exc).__name__,flush=True)
        time.sleep(1)
    raise RuntimeError("unable to verify range for "+ent["file"])

manifest = root / "logs" / ("torch-wheel-manifest.json" if kind == "torch" else kind + "-package-manifest.json")
if manifest.is_file():
    entries=json.loads(manifest.read_text())
else:
    from urllib.request import Request,urlopen
    rows=json.loads((root/"logs"/(kind+"-resolve.json")).read_text())["install"]
    entries=[]
    for row in rows:
        d=row["download_info"]; url=d["url"]
        if url.startswith("file:"): continue
        name=urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit("/",1)[-1])
        if urllib.parse.urlsplit(url).hostname!="files.pythonhosted.org" or "/" in name: raise ValueError("unexpected package origin")
        with urlopen(Request(url,method="HEAD"),timeout=25) as resp: size=int(resp.headers["Content-Length"])
        entries.append({"file":name,"url":url,"package":row["metadata"]["name"],"version":row["metadata"]["version"],"size":size,"sha256":d["archive_info"]["hashes"]["sha256"]})
    (root/"logs"/(kind+"-package-manifest.json")).write_text(json.dumps(entries,indent=2))
limit={"torch":9*2**30,"bc":2*2**30,"gs":512*2**20}[kind]
todo=[];merge=[]
for e in entries:
    dest=folder/e["file"]
    if not dest.exists() and kind!="torch":
        common=root/"cache/torch-wheels"/e["file"]
        if common.is_file() and common.stat().st_size==e["size"] and file_sha(common)==e["sha256"]:
            os.link(common,dest)
    if dest.is_file():
        if dest.stat().st_size!=e["size"] or file_sha(dest)!=e["sha256"]: raise ValueError("cached package hash mismatch")
        continue
    partial=folder/(e["file"]+".part")
    initial=partial.stat().st_size if partial.exists() else 0
    segs=[]
    for start in range(initial,e["size"],12*2**20):
        end=min(e["size"],start+12*2**20)-1
        fragment=parts/(e["sha256"]+"-"+str(start)+"-"+str(end))
        todo.append((e,start,end,fragment));segs.append(fragment)
    merge.append((e,dest,partial,segs))
reserved=sum(e["size"] for e,_,_,_ in merge)
if reserved>limit: raise RuntimeError("package transfer allotment exceeded")
print(kind,"files",len(merge),"reserved bytes",reserved,"ranges",len(todo),flush=True)
with concurrent.futures.ThreadPoolExecutor(9) as pool:
    fs=[pool.submit(fetch,j) for j in todo]
    for i,done in enumerate(concurrent.futures.as_completed(fs),1):
        done.result()
        if i%12==0: print("ranges",i,"/",len(todo),flush=True)
for e,dest,partial,segs in merge:
    with partial.open("ab") as out:
        for seg in segs:
            with seg.open("rb") as src:
                for block in iter(lambda:src.read(2**20),b""):out.write(block)
    if partial.stat().st_size!=e["size"] or file_sha(partial)!=e["sha256"]: raise ValueError("assembled package hash mismatch: "+e["file"])
    os.replace(partial,dest)
    for seg in segs: seg.unlink()
    print("verified",e["file"],e["size"],flush=True)
