#!/usr/bin/env python3
"""설치본 배포: 빌드한 설치본(game/build/dist/TENTH) + 서버 자료(lab_manifest.py 목록)를 한 묶음으로 만들어 훈련 허브의 배포
폴더(<자료>/hub/app)에 둔다. 다른 PC의 실행기(tenth-launch)는 시작할 때 허브의 /v1/app을 읽어 자기 VERSION과 다르면 받는다.

  .venv/bin/python packaging/tenth/publish.py [--dist DIST] [--out DIR] [--level 6]
  .venv/bin/python packaging/tenth/publish.py --manifest [--dist DIST]   # 설치본 폴더에 MANIFEST.json만(build.sh)

묶음 bundle-<sha256 앞 16자>.tar.gz:
  MANIFEST.json   {schema, version, files: {경로: {size, sha256, mode}}}  -- 받는 쪽이 푼 뒤 파일마다 확인
  app/...         설치본 폴더 그대로(update.sh가 rsync로 보내던 것)
  data/...        서버 자료(그 PC의 server_home 기준 상대 경로; install_lab.sh가 ~/F1tenth/tenth/로 보내던 것)
latest.json(허브가 /v1/app으로 그대로 내보냄): {schema, id, commit, built, source, file, bytes, sha256, unpacked_bytes, files,
  requires, published_at}. id = "<commit> <빌드 시각>"(VERSION의 두 줄): 같은 커밋의 다시 빌드도 다른 판이다.
묶음과 latest.json은 임시 이름으로 다 쓴 뒤 바꿔 단다(받는 쪽이 반쯤 쓴 것을 보지 않음). 묶음은 최신 것과 바로 앞 것만 남긴다
(받는 도중에 새로 배포돼도 받던 것을 마저 받게).
(12-01) 바뀐 파일만 받기: 파일마다 gzip 한 벌을 내용 주소로(files/<sha 앞 2자>/<sha>.gz, 같은 내용은 한 번만) + 이 판의 목록
(manifest-<목록 sha 앞 16자>.json = 묶음의 MANIFEST.json에 파일마다 gz 크기). latest.json의 manifest·manifest_sha256이 가리킨다.
실행기는 목록을 받아 자기 설치본·server_home의 파일과 sha256을 견주고 다른 것만 받는다(평소 화면 수정 = tenth.pck와 몇 파일).
최신·바로 앞 판의 목록이 쓰는 것만 남기고 나머지 gz는 지운다.
--out이 없으면 이 PC가 허브 PC(~/.config/tenth/hub.yaml)일 때만 배포하고, 아니면 아무것도 하지 않는다.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
HOME = os.path.expanduser("~")
SCHEMA_APP = "tenth.app/1"
SCHEMA_BUNDLE = "tenth.bundle/1"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def read_version(dist: str) -> dict:
    v = {}
    with open(os.path.join(dist, "VERSION"), encoding="utf-8") as f:
        for line in f:
            k, _, rest = line.strip().partition(" ")
            if k:
                v[k] = rest
    if not v.get("commit") or not v.get("built"):
        raise SystemExit(f"VERSION에 commit·built가 없습니다: {dist}/VERSION")
    return v


def version_id(v: dict) -> str:
    return f"{v['commit']} {v['built']}"


def _val(path: str, key: str) -> str:
    try:
        for line in open(path, encoding="utf-8"):
            if line.startswith(key + ":"):
                return line.split(":", 1)[1].split("#", 1)[0].strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def default_out() -> str:
    """허브 PC면 <config.yaml data>/hub/app(허브 서비스가 TENTH_DATA로 읽는 곳), 아니면 빈 문자열."""
    if not os.path.isfile(os.path.join(HOME, ".config", "tenth", "hub.yaml")):
        return ""
    data = _val(os.path.join(HOME, ".config", "tenth", "config.yaml"), "data") or os.path.join(
        HOME, "Applications", "TENTH", "data")
    return os.path.join(os.path.expanduser(data), "hub", "app")


def data_files(dist: str, manifest_py: str) -> list:
    """(원본, data/ 안의 상대 경로): lab_manifest.py의 목록(폴더는 안의 파일 전부, 링크는 따라감)."""
    r = subprocess.run([sys.executable, manifest_py, dist], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("서버 자료 목록을 만들지 못했습니다:\n" + r.stderr[-2000:])
    for ln in r.stderr.splitlines():
        print("  " + ln, file=sys.stderr)
    out = []
    for ln in r.stdout.splitlines():
        if "\t" not in ln:
            continue
        src, dst = ln.split("\t", 1)
        if os.path.isdir(src):
            for d, _dirs, files in os.walk(src, followlinks=True):
                for fn in sorted(files):
                    p = os.path.join(d, fn)
                    out.append((p, os.path.normpath(os.path.join(dst, os.path.relpath(p, src)))))
        elif os.path.isfile(src):
            out.append((src, os.path.normpath(dst)))
    seen, uniq = set(), []
    for s, d in out:
        if d.startswith("..") or os.path.isabs(d):
            raise SystemExit(f"자료 경로가 server_home 밖입니다: {d}")
        if d not in seen:
            seen.add(d)
            uniq.append((s, d))
    return uniq


def app_files(dist: str) -> list:
    out = []
    for d, dirs, files in os.walk(dist):
        rel_d = os.path.relpath(d, dist)
        if rel_d == ".":
            dirs[:] = [x for x in dirs if x not in ("logs", "run", "data")]    # 그 PC에서 생기는 것(설치본 밖)
        dirs.sort()
        for fn in sorted(files):
            p = os.path.join(d, fn)
            if os.path.islink(p):
                raise SystemExit(f"설치본에 링크가 있습니다(묶음은 파일만): {p}")
            out.append((p, os.path.normpath(os.path.join(rel_d, fn))))
    return out


def write_app_manifest(dist: str) -> str:
    """설치본 폴더의 MANIFEST.json(빌드가 씀): 실은 파일마다 크기·sha256. 실행기가 다음 갱신 때 사용자가 library에 더하거나
    고친 파일(코스·차·출발선)을 가려 새 판으로 옮기는 기준이다(rsync 설치도 같은 파일을 받음)."""
    files = {}
    for src, rel in app_files(dist):
        if rel == "MANIFEST.json":
            continue
        st = os.stat(src)
        files[rel] = {"size": st.st_size, "sha256": sha256_file(src), "mode": 0o755 if st.st_mode & 0o111 else 0o644}
    p = os.path.join(dist, "MANIFEST.json")
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"schema": "tenth.manifest/1", "id": version_id(read_version(dist)), "files": files}, f,
                  ensure_ascii=False, indent=0)
    os.replace(p + ".tmp", p)
    return p


def build_bundle(dist: str, out_dir: str, level: int = 6, with_data: bool = True, keep: int = 2, data=None) -> dict:
    """묶음 + latest.json. data = [(원본, server_home 기준 상대 경로)]를 주면 lab_manifest.py 대신 그것(시험용)."""
    t0 = time.time()
    v = read_version(dist)
    try:
        requires = json.load(open(os.path.join(dist, "REQUIRES.json"), encoding="utf-8"))
    except (OSError, ValueError):
        requires = {}
    entries = [(s, "app/" + d) for s, d in app_files(dist)]
    if data is not None:
        entries += [(s, "data/" + d) for s, d in data]
    elif with_data:
        entries += [(s, "data/" + d) for s, d in data_files(dist, os.path.join(HERE, "lab_manifest.py"))]
    files = {}
    for src, arc in entries:
        st = os.stat(src)
        files[arc] = {"size": st.st_size, "sha256": sha256_file(src), "mode": 0o755 if st.st_mode & 0o111 else 0o644}
    os.makedirs(out_dir, exist_ok=True)
    store = os.path.join(out_dir, "files")
    for src, arc in entries:                              # 파일마다 gzip 한 벌(내용 주소; 이미 있으면 그대로)
        sha = files[arc]["sha256"]
        gz = os.path.join(store, sha[:2], sha + ".gz")
        if not os.path.isfile(gz):
            os.makedirs(os.path.dirname(gz), exist_ok=True)
            tmp_gz = f"{gz}.{os.getpid()}.tmp"
            with open(src, "rb") as f, open(tmp_gz, "wb") as raw:
                with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=level, mtime=0) as g:
                    for blk in iter(lambda: f.read(1 << 20), b""):
                        g.write(blk)
            os.replace(tmp_gz, gz)
        files[arc]["gz"] = os.path.getsize(gz)
    manifest = {"schema": SCHEMA_BUNDLE, "id": version_id(v), "version": v, "files": files}
    mtext = json.dumps(manifest, ensure_ascii=False, indent=0).encode("utf-8")
    msha = hashlib.sha256(mtext).hexdigest()
    mname = f"manifest-{msha[:16]}.json"
    with open(os.path.join(out_dir, mname + ".tmp"), "wb") as f:
        f.write(mtext)
    os.replace(os.path.join(out_dir, mname + ".tmp"), os.path.join(out_dir, mname))
    tmp = os.path.join(out_dir, f".bundle-{os.getpid()}.part")
    mtime = int(time.time())
    with open(tmp, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=level, mtime=mtime) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
                mb = json.dumps(manifest, ensure_ascii=False, indent=0).encode("utf-8")
                ti = tarfile.TarInfo("MANIFEST.json")
                ti.size, ti.mtime, ti.mode = len(mb), mtime, 0o644
                tar.addfile(ti, io.BytesIO(mb))
                for src, arc in entries:
                    ti = tarfile.TarInfo(arc)
                    ti.size, ti.mtime, ti.mode = files[arc]["size"], mtime, files[arc]["mode"]
                    with open(src, "rb") as f:
                        tar.addfile(ti, f)
    sha = sha256_file(tmp)
    name = f"bundle-{sha[:16]}.tar.gz"
    os.replace(tmp, os.path.join(out_dir, name))
    latest_p = os.path.join(out_dir, "latest.json")
    try:
        prev_doc = json.load(open(latest_p, encoding="utf-8"))
        prev, prev_man = prev_doc.get("file"), prev_doc.get("manifest")
    except (OSError, ValueError, AttributeError):
        prev, prev_man = None, None
    doc = {"schema": SCHEMA_APP, "id": version_id(v), "commit": v["commit"], "built": v["built"],
           "source": v.get("source", ""), "file": name, "bytes": os.path.getsize(os.path.join(out_dir, name)),
           "sha256": sha, "unpacked_bytes": sum(f["size"] for f in files.values()), "files": len(files),
           "requires": requires, "published_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "manifest": mname, "manifest_sha256": msha,
           "delta_bytes": sum(f["gz"] for f in files.values())}
    with open(latest_p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    os.replace(latest_p + ".tmp", latest_p)
    keep_names = {name} | ({prev} if prev and keep > 1 else set())
    keep_mans = {mname} | ({prev_man} if prev_man and keep > 1 else set())
    used = set()
    for mn in keep_mans:                                   # 남길 목록들이 쓰는 gz만 남김
        try:
            used |= {e["sha256"] for e in json.load(open(os.path.join(out_dir, mn), encoding="utf-8"))["files"].values()}
        except (OSError, ValueError, KeyError):
            pass
    for d, _dirs, fns in os.walk(store):
        for fn in fns:
            if fn.endswith(".gz") and fn[:-3] not in used:
                os.remove(os.path.join(d, fn))
    for fn in os.listdir(out_dir):
        if fn.startswith("manifest-") and fn.endswith(".json") and fn not in keep_mans:
            os.remove(os.path.join(out_dir, fn))
    for fn in os.listdir(out_dir):
        if fn.startswith("bundle-") and fn.endswith(".tar.gz") and fn not in keep_names:
            os.remove(os.path.join(out_dir, fn))
        elif fn.startswith(".bundle-") and fn.endswith(".part") and fn != os.path.basename(tmp):
            try:
                if time.time() - os.path.getmtime(os.path.join(out_dir, fn)) > 3600:
                    os.remove(os.path.join(out_dir, fn))
            except OSError:
                pass
    doc["_seconds"] = round(time.time() - t0, 1)
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dist", default=os.path.join(REPO, "game", "build", "dist", "TENTH"))
    ap.add_argument("--out", default="")
    ap.add_argument("--level", type=int, default=6, help="gzip 압축 단계")
    ap.add_argument("--no-data", action="store_true", help="서버 자료를 넣지 않음(시험용)")
    ap.add_argument("--manifest", action="store_true", help="설치본 폴더에 MANIFEST.json만 씀(build.sh가 부름)")
    a = ap.parse_args(argv)
    if a.manifest:
        print(f"[publish] {write_app_manifest(a.dist)}")
        return 0
    out = a.out or default_out()
    if not out:
        print("[publish] 이 PC는 허브 PC가 아닙니다(~/.config/tenth/hub.yaml 없음): 배포하지 않음")
        return 0
    if not os.path.isfile(os.path.join(a.dist, "tenth.x86_64")):
        print(f"[publish] 빌드가 없습니다: {a.dist} (packaging/tenth/build.sh 먼저)", file=sys.stderr)
        return 1
    doc = build_bundle(a.dist, out, level=a.level, with_data=not a.no_data)
    print(f"[publish] {doc['id']} -> {os.path.join(out, doc['file'])} ({doc['bytes'] / 1e6:.1f} MB, 풀면 "
          f"{doc['unpacked_bytes'] / 1e6:.0f} MB, 파일 {doc['files']}개, {doc['_seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
