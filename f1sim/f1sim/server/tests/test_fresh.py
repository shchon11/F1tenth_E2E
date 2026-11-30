"""새로 받은 저장소(체크포인트·~/.f1sim/maps·하위 모듈·/data/compbench·접근 경로 없이) 시험: 기준선의 바탕 저장 파일을 계약으로
만들기, 학습된 드라이버만 파일이 있어야 함, 코스 지도는 library 먼저, 저장된 배치 은행이 없으면 알림, 훈련 접근 경로는 사용자
설정(빈 예시 값은 읽지 않음), 설치의 옮기기. GPU 없이. 실행: python3 game/tools/tenth.py test
"""
import getpass
import importlib.util
import json
import os
import re

import yaml

from f1sim.server import data_paths as DP
from f1sim.server import host as HOST
from f1sim.server import library as LIB
from f1sim.server import training as TR


#: 저장소에 두지 않는 주소(사설 10/8·172.16/12·192.168/16, Tailscale 100.64/10). 주소·계정은 사용자 설정에만
PRIVATE_ADDR = re.compile(r"\b(10\.\d{1,3}|172\.(1[6-9]|2\d|3[01])|192\.168|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d{1,3}\.\d{1,3}\b")


def test_host_checkpoint_from_contract(tmp_path):
    """바탕 파일이 없으면 계약(library/baselines/host_contract.json)으로 같은 계약의 파일을 만든다: 실행기가 읽는 길(state_kind·
    contract·load_actor2) 그대로 읽히고, 두 번째는 만든 것을 다시 씀. 있으면 그 파일 그대로."""
    from f1sim.viewer import state_policy as SP
    from f1sim.learn import plan_policy as PP
    p = HOST.resolve(str(tmp_path / "missing.pt"), cache=str(tmp_path / "host"))
    assert os.path.isfile(p) and p.startswith(str(tmp_path / "host"))
    assert SP.state_kind(p) == "plan"
    ck = SP.load(p)
    c = json.load(open(HOST.CONTRACT, encoding="utf-8"))
    assert SP.contract(ck, "plan") == {"beams": int(c["beams"]), "frames": 3, "stride": 1, "reverse_ext": 0.0, "repeat": 4}
    assert ck["args"]["lidar_mount_x"] == c["args"]["lidar_mount_x"]
    PP.load_actor2(ck, "cpu", check_mount=False)
    m = os.path.getmtime(p)
    assert HOST.resolve("", cache=str(tmp_path / "host")) == p and os.path.getmtime(p) == m
    real = tmp_path / "real.pt"
    real.write_bytes(b"x")
    assert HOST.resolve(str(real), cache=str(tmp_path / "host")) == str(real)
    assert getpass.getuser() not in open(HOST.CONTRACT, encoding="utf-8").read()       # 이 PC의 계정 이름이 없음


def test_catalog_baselines_need_no_checkpoint(monkeypatch, tmp_path):
    """기준선은 저장 파일 없이도 고를 수 있고, 학습된 드라이버는 파일이 없으면 '체크포인트 없음'."""
    lib = LIB.Library()
    for d in lib.drivers:
        if d["kind"] == "learned":
            d["checkpoint"] = dict(d.get("checkpoint") or {}, path=str(tmp_path / "none.pt"))
        else:
            d["host_checkpoint"] = str(tmp_path / "none.pt")
    cat = lib.catalog()
    by = {d["id"]: d for d in cat["drivers"]}
    assert by["ftg"]["available"] is True and by["hyu-ws-5398fba"]["available"] is True
    assert by["scan31b-u475"]["available"] is False and by["scan31b-u475"]["why_not"] == "체크포인트 없음"


def test_course_maps_library_first(tmp_path, monkeypatch):
    """지도 등록부: library/course_maps의 등록부 꼴 폴더(ifac2026_scan = korea26_scan)를 먼저, 사용자 등록부의 나머지를 덧붙여 링크로
    모은 폴더. 하위 모듈 지도 둘은 library 사본(같은 바이트)."""
    user = tmp_path / "user_maps"
    (user / "other_map").mkdir(parents=True)
    (user / "korea26_scan").mkdir()
    monkeypatch.setenv("F1SIM_MAPS", str(user))
    out = DP.maps_overlay(str(tmp_path / "overlay"))
    links = {n: os.path.realpath(os.path.join(out, n)) for n in os.listdir(out)}
    assert links["korea26_scan"] == os.path.realpath(os.path.join(DP.COURSE_MAPS, "ifac2026_scan"))
    assert links["other_map"] == os.path.realpath(user / "other_map")
    for mid, rel in DP.SUBMODULE_COPIES.items():
        p = os.path.join(DP.COURSE_MAPS, rel)
        assert os.path.isfile(p), p
        src = yaml.safe_load(open(os.path.join(os.path.dirname(p), "source.yaml"), encoding="utf-8"))
        assert src["maps"][0]["id"] == mid and src["maps"][0]["source"]["license"]


def test_saved_bank_missing_is_reported(tmp_path):
    """저장된 배치 은행이 이 PC에 없으면 목록이 알림(saved_missing): 무작위 번호가 은행 배치 대신 무작위로 놓인다."""
    lib = LIB.Library()
    c = next(x for x in lib.courses if x["id"] == "kr26-hall")
    c["layouts"] = dict(c["layouts"], saved=dict(c["layouts"]["saved"], bank=str(tmp_path / "no_bank")))
    cc = next(x for x in lib.catalog()["courses"] if x["id"] == "kr26-hall")
    assert cc["saved_missing"] is True and cc["saved_layouts"] == 0
    from f1sim.server.server import LY_bank_count
    assert LY_bank_count(c["layouts"]) == 999                 # 화면에 무작위 #번호가 남는다(은행 대신 무작위)
    assert LY_bank_count({"saved": c["layouts"]["saved"]}) == 0


def test_training_access_paths_from_user_config(tmp_path):
    """저장소의 training.yaml에는 접근 경로가 없다(빈 local·remote). 예시 파일을 그대로 복사한 사용자 설정(빈 값)은 읽지 않고,
    채운 사용자 설정은 쓴다. 저장소 세계 파일 이름은 f1sim/learn/configs 기준."""
    repo = yaml.safe_load(open(os.path.join(LIB.LIBRARY, "training.yaml"), encoding="utf-8"))
    assert repo["local"] == [] and repo["remote"] == []
    text = open(os.path.join(LIB.LIBRARY, "training.yaml"), encoding="utf-8").read()
    for bad in (getpass.getuser() + "@", "/data1", "docs/pm"):
        assert bad not in text, bad
    assert not PRIVATE_ADDR.search(text), PRIVATE_ADDR.search(text)                 # 사설·Tailscale 주소 없음
    ex = os.path.join(LIB.LIBRARY, "training.example.yaml")
    c = TR.load_config(os.path.join(LIB.LIBRARY, "training.yaml"), pc=ex)
    assert c["local"] == [] and c["remote"] == []
    pc = tmp_path / "pc.yaml"
    pc.write_text("remote:\n  - name: R\n    hops: []\n    runs: /r/runs\nlocal:\n  - path: /x/runs\n")
    c = TR.load_config(os.path.join(LIB.LIBRARY, "training.yaml"), pc=str(pc))
    assert [r["name"] for r in c["remote"]] == ["R"] and c["local"] == [{"path": "/x/runs"}]
    w = TR.world_for(c, "local", ["kr26-hall"], LIB.Library())
    assert w["path"] == os.path.join(TR.CONFIGS, "plan_world_korea26scan_qual.json")
    cmd = TR.command(c, {"name": "n", "question": "q", "courses": ["kr26-hall"], "recipe": "p1_a3",
                         "where": {"kind": "remote", "source": "R", "gpu": 1}}, LIB.Library())
    assert "실행 스크립트 자리" in cmd["problems"]           # (12-01) 원격의 실행 스크립트 자리(scripts)가 없음


def test_install_moves_old_access_paths(tmp_path):
    """설치의 옮기기(packaging/tenth/migrate_training.py): 예전 설치본 값 -> 사용자 설정, 사용자 값이 이김, 다시 돌려도 같음."""
    spec = importlib.util.spec_from_file_location(
        "migrate_training", os.path.join(LIB.REPO, "packaging", "tenth", "migrate_training.py"))
    MT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(MT)
    old = tmp_path / "old.yaml"
    old.write_text(yaml.safe_dump({"local": [{"path": "/d/runs", "envs": 768}],
                                   "remote": [{"name": "R", "hops": ["u@h", "R"], "runs": "/r/runs", "launch": "x.sh"}],
                                   "worlds": [{"courses": ["kr26-hall"], "local": "/abs/w.json", "remote": "/r/w.json"}]}))
    user = tmp_path / "cfg" / "training.yaml"
    user.parent.mkdir()
    user.write_text("remote:\n  - name: R\n    hops: [\"R\"]\n")
    assert MT.main([str(old), str(user)]) == 0
    got = yaml.safe_load(open(user))
    assert got["remote"][0]["hops"] == ["R"] and got["remote"][0]["runs"] == "/r/runs" and got["remote"][0]["launch"] == "x.sh"
    assert got["local"] == [{"path": "/d/runs", "envs": 768}] and got["worlds"][0]["remote"] == "/r/w.json"
    before = user.read_text()
    assert MT.main([str(old), str(user)]) == 0 and user.read_text() == before
    assert MT.main([os.path.join(LIB.LIBRARY, "training.yaml"), str(user)]) == 0 and user.read_text() == before
