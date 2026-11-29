"""M6-S 센서 부품 목록 만들기: PM 센서 목록(docs/pm/sensors-2026-11-29/{lidars,imus}.yaml)과 규격서 PDF 대조
(docs/pm/sim-m6-2026-11-29/verify_sensors.yaml)에서 차고 부품 목록 library/parts/{lidars,imus}.parts.yaml을 만든다.
값 하나 = 차 문서(library/cars/*.car.yaml)와 같은 양 사전 {v, u, src, status?, range?, ref, note?}.
  python docs/pm/sim-m6-2026-11-29/tools/build_parts.py            # 두 파일을 쓰고 검사
  python docs/pm/sim-m6-2026-11-29/tools/build_parts.py --check    # 쓰지 않고 있는 파일만 검사
PM 규칙: verified -> src spec. partial -> PDF에 없는 값(not_in_pdf)은 status unverified. mismatch -> 어긋난 값은 PDF 값 +
note 'YAML x vs PDF y (쪽)'. no_pdf -> 모든 값 unverified. 모델마다 고른 것(어느 정확도 문구를 쓰는지, 대역폭, 오프셋 등)은
아래 LIDARS / IMUS 사전에 이유와 함께 적는다. 무거운 것 없음(torch 안 씀): params.py는 파일 하나만 읽어 기본값을 꺼낸다.
"""
import argparse
import datetime
import importlib.util
import math
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
PM_DIR = os.path.join(ROOT, "docs", "pm", "sensors-2026-11-29")
VERIFY = os.path.join(ROOT, "docs", "pm", "sim-m6-2026-11-29", "verify_sensors.yaml")
CAR = os.path.join(ROOT, "library", "cars", "traxxas-slash-4x4.car.yaml")
PARAMS = os.path.join(ROOT, "f1sim", "f1sim", "params.py")
OUT_DIR = os.path.join(ROOT, "library", "parts")
SCRIPT = "docs/pm/sim-m6-2026-11-29/tools/build_parts.py"

G = 9.80665
D2R = math.pi / 180
SRCS = ("measured", "estimated", "spec", "assumed")
STATUSES = ("measured", "lower_bound", "not_identified", "not_applied", "unverified")
REAR_90 = [[2.35619, 3.14159], [-3.14159, -2.35619]]
REAR_90_REF = "가정: 데크 위 360° 센서의 뒤 90°는 차체(전지·컴퓨터)에 가림 -- UST-10LX 270°가 보지 않는 쪽과 같음"
LIDAR_KEYS = ("fov", "beams", "rate", "range_max", "range_min", "noise", "noise_rel", "noise_quad", "occlusion")
IMU_KEYS = ("rate", "gyro_noise", "accel_noise", "bandwidth", "accel_range", "quant_gyro", "quant_accel",
            "gyro_bias", "accel_bias")

SLAMTEC_BANDS = [(3, 1.0, "pct2"), (5, 2.0, "pct2"), (25, 2.5, "pct2")]
SLAMTEC_TEXT = "Accuracy: 1% of the range (<=3 m); 2% of the range (3-5 m); 2.5% of the range (5-25m)"
HOKUYO_167 = "https://www.hokuyo-aut.jp/search/single.php?serial=167 (제품 페이지 표; 규격서 PDF는 회원 전용)"
HOKUYO_20_TEXT = "Accuracy ±40 mm; Repeated accuracy σ < 30 mm (factory standard testing conditions, white Kent sheet)"

# ---------------------------------------------------------------------------------------------- 2D LiDAR: 모델마다 고른 것
# 키 = PM 목록(lidars.yaml)의 model. name = 사람이 읽는 이름. pdf = /data/tenth/datasheets의 파일(대조에 쓴 것).
# url = PDF에 없는 값의 출처(제품 페이지). beams: ("printed",) 규격서에 찍힌 점 수 / ("calc",) 샘플 주기 / 스캔 주기 /
# ("fov", 분해능°) 시야 / 분해능 + 1(양 끝 포함, Hokuyo·SICK처럼 샘플 주기가 안 적힌 것).
# noise kind: half = '±x'·'계통/절대 오차 x'를 2σ로 봄(σ = x/2) / sigma = 통계 오차·STD·1σ를 그대로 /
# pct = 거리의 x %(stat이면 1σ, 아니면 2σ) / fit_tri = 삼각측량 띠 끝점에 σ = a·r + b·r² (a, b >= 0) 최소제곱 /
# fit_lin = 띠 끝점에 σ = c + a·r (c, a >= 0) 최소제곱. 띠 how: pct2 = 거리의 % (2σ), pct1 = 거리의 % (1σ),
# mm2 = ±mm (2σ), mm1 = STD mm (1σ). 띠 끝 거리는 range_max에서 자름.
LIDARS = {
    # 이 차의 센서: 실측이 규격을 이김 -> 차 문서 lidar.{fov, beams, rate, range_max, noise}를 그대로 복사
    "UST-10LX": dict(name="Hokuyo UST-10LX", principle="tof", pdf="UST-10LX_mirror-bremen.pdf", car=True,
                     note="측정 방식(ToF)은 규격서에 안 적힘", weight_note="케이블 빼고"),
    # 반복 정확도 σ<30 mm를 잡음으로(정확도 ±40 mm는 계통 오차: 설계서 '±x는 잡음이 아니라 치우침')
    "UST-10LX-H01": dict(name="Hokuyo UST-10LX-H01", principle="tof", pdf="UST-10LX-H01_mirror-inesctec.pdf",
                         beams=("printed",), note="측정 방식(ToF)은 규격서에 안 적힘", weight_note="케이블 빼고",
                         range_note="흰 켄트지 10 m · 확산 반사 10 % 4 m · 최대 검출 30 m",
                         noise=dict(kind="sigma", x=30, word="반복 정확도 σ<30 mm",
                                    extra="상한값. 정확도 ±40 mm는 계통 오차라 잡음에 안 씀. 같은 계열 UST-10LX 실차 측정 4.4 mm")),
    # 제품 페이지 인쇄본뿐(no_pdf). 정확도 띠 1/2/2.5 %는 사용자 규칙의 예 그대로 삼각측량 맞춤
    "RPLIDAR A1M8": dict(name="SLAMTEC RPLIDAR A1M8", principle="triangulation",
                         pdf="RPLIDAR-A1M8_farnell-3161941_mirror-farnell.pdf",
                         url="http://www.slamtec.com/en/lidar/a1spec (제품 페이지)", beams=("printed", 1450.0),
                         range_note="반사율 안 적힘 · A1M8-R4 이하는 6 m",
                         noise=dict(kind="fit_tri", bands=SLAMTEC_BANDS, text=SLAMTEC_TEXT)),
    # 어긋남: 점 수. 규격 표(p.9)의 '전형 주기는 한 바퀴 400샘플에서 잼'을 따름(표가 서문보다 앞섬). 잡음은 제품 페이지 띠
    # (A2 공통, PDF에 없음 -> 미확인); PDF p.9는 분해능 줄만 있음
    "RPLIDAR A2M8": dict(name="SLAMTEC RPLIDAR A2M8", principle="triangulation", pdf="RPLIDAR-A2M8_v2.5_en_mirror-farnell.pdf",
                         url="http://www.slamtec.com/en/lidar/a2spec (제품 페이지)",
                         beams=("printed", 400.0, "YAML 800 vs PDF 400 (p.9 표: 전형 주기는 한 바퀴 400샘플에서 잼, 각 분해능 typ "
                                                  "0.9°). 같은 PDF의 샘플 8000 Hz / 10 Hz와 서문(p.3) 0.45°는 800 -- 표를 따름"),
                         range_note="흰 물체 반사 70 % (A2M8-R4; R3 이하 8 m)",
                         noise=dict(kind="fit_tri", bands=SLAMTEC_BANDS, text=SLAMTEC_TEXT, unverified=True,
                                    acc_ref="url",
                                    extra="제품 페이지(A2 공통) 정확도 띠. 규격서 p.9는 분해능 '<0.5 mm (<1.5 m), <1% of the "
                                          "distance'만")),
    # 정확도 숫자는 제품 페이지 띠뿐(partial, not_in_pdf -> 미확인)
    "RPLIDAR A2M12": dict(name="SLAMTEC RPLIDAR A2M12", principle="triangulation",
                          pdf="RPLIDAR-A2M12_v1.0_en_mirror-robotshop.pdf",
                          url="http://www.slamtec.com/en/lidar/a2spec (제품 페이지)", beams=("calc",),
                          range_note="흰 물체 12 m · 검은 물체 10 m",
                          noise=dict(kind="fit_tri", bands=SLAMTEC_BANDS, text=SLAMTEC_TEXT,
                                     extra="제품 페이지(A2 공통) 정확도 띠. 규격서에 숫자 없음")),
    # 어긋남: 주기. 규격 표(p.9) 15 Hz를 따름(서문 p.3과 각 분해능 0.225°@16 kHz는 10 Hz). 최소 거리·정확도는 제품 페이지
    "RPLIDAR A3M1": dict(name="SLAMTEC RPLIDAR A3M1", principle="triangulation", pdf="RPLIDAR-A3M1_v1.0_en_mirror-mtender.pdf",
                         url="http://www.slamtec.com/en/lidar/a3spec (제품 페이지)",
                         rate=(15.0, "YAML 10 vs PDF 15 (p.9 표 'Typical value: 15 Hz'). 같은 PDF 서문(p.3)은 10 Hz, 각 분해능 "
                                     "0.225°@16 kHz도 10 Hz에 맞음 -- 표를 따름"),
                         beams=("calc",), sample_rate=16000.0,       # YAML은 'Enhanced 16000; Outdoor 16000 or 10000' 글
                         range_min=(0.2, "제품 페이지 'Min operating range 0.2 m'"),
                         range_note="흰 물체 25 m · 검은 물체 10 m (Enhanced 모드)",
                         noise=dict(kind="fit_tri", bands=SLAMTEC_BANDS, text=SLAMTEC_TEXT,
                                    extra="제품 페이지(A3) 정확도 띠. 규격서에 숫자 없음")),
    "RPLIDAR S1": dict(name="SLAMTEC RPLIDAR S1", principle="tof", pdf="RPLIDAR-S1_v1.3_en_mirror-sparkfun.pdf",
                       beams=("calc",), range_min=(None, "규격 'Blind Range 0.1cm' 그대로 (10 cm의 오타일 수 있음)"),
                       range_note="흰 물체 40 m · 검은 물체 10 m",
                       noise=dict(kind="half", x=50, word="정확도 ±5 cm", extra="분해능 3 cm는 안 씀")),
    "RPLIDAR S2 (S2M1-R2)": dict(name="SLAMTEC RPLIDAR S2", principle="tof", pdf="RPLIDAR-S2M1_v2.3_en_mirror-gargantua.pdf",
                                 beams=("calc",), range_note="반사 90 % 30 m · 10 % 10 m", weight_note="제품 페이지는 190 g",
                                 noise=dict(kind="half", x=30, word="정확도 ±30 mm (typ, 반사 90 %)")),
    "RPLIDAR S3 (S3M1-R2)": dict(name="SLAMTEC RPLIDAR S3", principle="tof", pdf="RPLIDAR-S3_v1.0_en_mirror-openzeka.pdf",
                                 beams=("calc",), range_note="반사 70 % 40 m · 10 % 15 m · 2 % 5 m",
                                 noise=dict(kind="half", x=30, word="정확도 ±30 mm (25 °C, 반사 10~90 %)")),
    "RPLIDAR C1 (C1M1)": dict(name="SLAMTEC RPLIDAR C1", principle="tof", pdf="RPLIDAR-C1_v1.1_en_mirror-shopify.pdf",
                              beams=("calc",), range_note="반사 70 % 12 m · 10 % 6 m",
                              noise=dict(kind="half", x=30, word="정확도 ±30 mm (25 °C, 반사 10~90 %)")),
    # 기본 주기가 안 적힘 -> 각 분해능 표 가운데 열 7 Hz. 근거리 '계통 오차 2 cm'(2σ)와 1~6 m '통계 오차 3.5 %'(1σ)를 띠로 맞춤
    "YDLIDAR X4": dict(name="YDLIDAR X4", principle="triangulation", pdf="YDLIDAR-X4_V2.0_mirror-kamami.pdf",
                       rate=(7.0, "기본 주기는 안 적힘: 범위 6~12 Hz, 각 분해능 표 가운데 열 7 Hz를 씀"), beams=("calc",),
                       range_note="실내, 반사 80 % (규격 '>10 m')",
                       noise=dict(kind="fit_tri", bands=[(1, 20, "mm2"), (6, 3.5, "pct1")],
                                  extra="'Statistical Error'는 1σ로 그대로")),
    # X4와 같은 숫자지만 '상대 오차 3.5 %'는 통계(1σ)라는 말이 없어 2σ로 봄(규칙대로)
    "YDLIDAR X4 Pro": dict(name="YDLIDAR X4 Pro", principle="triangulation", pdf="YDLIDAR-X4PRO_mirror-akizuki.pdf",
                           rate=(7.0, "기본 주기는 안 적힘: 범위 6~12 Hz, 각 분해능 표 가운데 열 7 Hz를 씀"), beams=("calc",),
                           range_note="실내, 반사 80 %",
                           noise=dict(kind="fit_tri", bands=[(1, 20, "mm2"), (6, 3.5, "pct2")],
                                      extra="X4는 같은 3.5 %를 'Statistical Error'로 적음(1σ). 여기 'Relative error'는 2σ로 봄")),
    # 어긋남: 최소 거리. 기본 샘플 9 kHz의 PDF 값 0.26 m. 정확도 표 없음 -> 분해능 '<1 % (>2 m)'을 비율 하나로
    "YDLIDAR G4": dict(name="YDLIDAR G4", principle="triangulation", pdf="YDLIDAR-G4_mirror-generationrobots.pdf",
                       beams=("calc",),
                       range_min=(0.26, "YAML 0.1 vs PDF 0.26 (p.4: 0.10 m @4 kHz, 0.22 m @8 kHz, 0.26 m @9 kHz; 기본 9 kHz)"),
                       range_note="반사율 안 적힘",
                       noise=dict(kind="pct", pct=1.0, stat=False, word="거리 분해능 <1 % (>2 m)",
                                  extra="정확도 표 없음: 분해능 값을 씀. <0.5 mm (<2 m)는 안 씀")),
    # 평균 오차 띠가 거리로 줄어듦(±60 -> ±40) -> 가까운 띠(0.05~5 m, 차가 벽을 읽는 거리)를 씀
    "YDLIDAR TG15": dict(name="YDLIDAR TG15", principle="tof", pdf="YDLIDAR-TG15_mirror-soselectronic.pdf", beams=("calc",),
                         range_note="반사 80 %",
                         noise=dict(kind="half", x=60, word="평균 오차 ≤±60 mm (0.05~5 m)",
                                    extra="먼 띠(5~15 m) ±40 mm는 더 작아 안 씀")),
    # 규격서는 '분해능(ranging resolution) ±4 cm'라 적음: 유일한 정확도 숫자라 ±x로 봄
    "YDLIDAR TG30": dict(name="YDLIDAR TG30", principle="tof", pdf="YDLIDAR-TG30_mirror-robotshop.pdf", beams=("calc",),
                         range_note="반사 80 %",
                         noise=dict(kind="half", x=40, word="±4 cm",
                                    extra="규격서는 'Ranging resolution ±4 cm'로 적음: 정확도로 봄")),
    "YDLIDAR T-mini Pro": dict(name="YDLIDAR T-mini Pro", principle="tof", pdf="YDLIDAR-T-mini-Pro_V0.2.0_220831_mirror-robu.pdf",
                               beams=("calc",), range_note="반사 80 % 12 m · 10 % 4 m",
                               noise=dict(kind="half", x=20, word="계통 오차 20 mm (typ, 0.05~12 m)")),
    "LDROBOT LD06": dict(name="LDROBOT LD06", principle="tof", pdf="LDROBOT-LD06_mirror-enacrobotique.pdf", beams=("calc",),
                         range_note="반사 70 %", weight_note="케이블 빼고",
                         noise=dict(kind="half", x=30, word="측거 정확도 typ 30 mm", extra="최대 45 mm, 분해능 15 mm")),
    # 표준편차 10 mm를 씀(±45 mm는 100회 평균의 치우침)
    "LDROBOT LD19": dict(name="LDROBOT LD19", principle="tof", pdf="LDROBOT-LD19_Datasheet_V1.0_mirror-github-mfkiwl.pdf",
                         beams=("calc",), range_note="반사 70 %", weight_note="케이블 빼고",
                         noise=dict(kind="sigma", x=10, word="측거 표준편차 typ 10 mm",
                                    extra="−45~+45 mm(100회 평균)는 계통 오차라 안 씀. 0.3 m 안은 정확도 요구 없음")),
    # 띠마다 STD를 씀(사용자 규칙): 바닥 + 거리 비례로 맞춤
    "LDROBOT STL-27L": dict(name="LDROBOT STL-27L", principle="tof", pdf="LDROBOT-STL-27L_V0.3_mirror-ampheo.pdf",
                            beams=("calc",), range_note="흰 물체 80 % 25 m · 검은 물체 4 % 10 m",
                            weight_note="규격서에 'TBD'",
                            noise=dict(kind="fit_lin", bands=[(2, 5, "mm1"), (8, 15, "mm1"), (25, 25, "mm1")],
                                       extra="±15/±20/±30 mm는 안 씀. '>8 m' 띠 끝은 최대 거리 25 m")),
    # 제품 페이지뿐(no_pdf): 모든 값 미확인. 샘플 주기 없음 -> 시야 / 분해능 + 1
    "Hokuyo UST-20LX": dict(name="Hokuyo UST-20LX", principle="tof", pdf=None, url=HOKUYO_167, beams=("fov", 0.25),
                            note="측정 방식(ToF)은 제품 페이지에 안 적힘", weight_note="케이블 빼고",
                            range_note="흰 켄트지 20 m · 확산 반사 10 % 8 m · 최대 검출 60 m",
                            noise=dict(kind="sigma", x=30, word="반복 정확도 σ<30 mm", text=HOKUYO_20_TEXT,
                                       extra="상한값. 정확도 ±40 mm는 계통 오차라 잡음에 안 씀")),
    "Hokuyo UST-20LX-H01": dict(name="Hokuyo UST-20LX-H01", principle="tof", pdf=None, url=HOKUYO_167, beams=("fov", 0.125),
                                note="측정 방식(ToF)은 제품 페이지에 안 적힘", weight_note="케이블 빼고",
                                range_note="흰 켄트지 20 m · 확산 반사 10 % 8 m · 최대 검출 60 m",
                                noise=dict(kind="sigma", x=30, word="반복 정확도 σ<30 mm", text=HOKUYO_20_TEXT,
                                           extra="상한값. 정확도 ±40 mm는 계통 오차라 잡음에 안 씀")),
    # 위상차 방식: '±30 mm (≤1 m)'와 '±3 % (≤4 m)'를 띠로 맞춤 -> 거리의 1.5 %와 같음
    "Hokuyo URG-04LX-UG01": dict(name="Hokuyo URG-04LX-UG01", principle="phase",
                                 pdf="Hokuyo-URG-04LX-UG01_spec_mirror-sensotek.pdf", beams=("printed",),
                                 range_note="흰 켄트지 70×70 mm (제품 페이지는 5.6 m)", weight_note="약",
                                 noise=dict(kind="fit_lin", bands=[(1, 30, "mm2"), (4, 3.0, "pct2")])),
    "Hokuyo UTM-30LX": dict(name="Hokuyo UTM-30LX", principle="tof", pdf=None,
                            url="https://www.hokuyo-aut.jp/search/single.php?serial=169 (제품 페이지 표)", beams=("fov", 0.25),
                            note="측정 방식(ToF)은 제품 페이지에 안 적힘", weight_note="케이블 포함",
                            range_note="흰 켄트지 500 mm 이상 · 최대 검출 60 m",
                            noise=dict(kind="fit_lin", bands=[(10, 30, "mm2"), (30, 50, "mm2")])),
    # 통계 오차 <20 mm를 씀. YAML의 '<10 mm(10 %, 6 m)'는 TiM571 규격서에만 있어 빼고 PDF에 있는 부분만 -> 대조됨
    "SICK TiM551": dict(name="SICK TiM551", principle="tof", pdf="SICK-TiM551_datasheet.pdf", beams=("fov", 1.0),
                        range_note="작동 범위 10 m · 반사 10 %에서 8 m", weight_note="연결 케이블 빼고",
                        noise=dict(kind="sigma", x=20, word="통계 오차 <20 mm (typ, 반사 90 %, 최대 거리까지)", verified=True,
                                   text="Systematic error ± 60 mm; Statistical error < 20 mm (typ, 90% remission up to max range)",
                                   extra="계통 오차 ±60 mm는 안 씀. YAML의 '<10 mm (반사 10 %, 6 m)'는 TiM571 규격서에만 있어 뺌")),
    # 0.33°는 1/3°의 반올림(270/0.33은 정수가 아님) -> 270 / (1/3) + 1 = 811
    "SICK TiM571": dict(name="SICK TiM571", principle="tof", pdf="SICK-TiM571_datasheet.pdf",
                        beams=("fov", 1 / 3, "규격 0.33°는 1/3°의 반올림으로 봄 (270/0.33은 정수가 아님)"),
                        range_note="작동 범위 25 m · 반사 10 %에서 8 m", weight_note="연결 케이블 빼고",
                        noise=dict(kind="sigma", x=20, word="통계 오차 <20 mm (typ, 반사 90 %, 최대 거리까지)",
                                   extra="계통 오차 ±60 mm는 안 씀. 반사 10 %·6 m까지는 <10 mm")),
}

# ---------------------------------------------------------------------------------------------- IMU: 모델마다 고른 것
# 키 = PM 목록(imus.yaml)의 model. 'VESC 6 family ... chip map only'는 부품이 아니라 뺌(차 쪽 VESC는 따로 만듦).
# bw = (Hz, src, ref쪽 또는 None, note): 규격서에 ~100 Hz ODR의 필터 대역이 있으면 그것(spec), 없으면 ODR/2.5 = 40 Hz(assumed).
# gyro/accel = 잡음 밀도(°/s/√Hz, µg/√Hz)와 쪽. rms_at = 밀도 대신 rms가 찍힌 대역(WT901). from_ = 규격서에 잡음이 없어
# 다른 규격서 값으로 가정한 것(src assumed, not_identified). gfs/afs = 고른 범위(°/s, g)와 쪽. gbits/abits = (비트, 쪽)
# 또는 (16, None) = 비트 수가 안 적혀 16비트로 가정. gbias/abias = (±x, 쪽, note) 영점 오프셋(°/s, mg), 없으면 None.
IMUS = {
    # ODR 100 Hz의 자이로 3 dB 차단 39.9 Hz(p.21). 가속 오프셋은 기판에 납땜한 뒤 값(부품에 달린 상태)
    "BMI160": dict(name="Bosch BMI160", pdf="BMI160_bosch.pdf",
                   bw=(39.9, "spec", 21, "자이로 ODR 100 Hz의 3 dB 차단 (가속 ODR 100 Hz는 40.5 Hz, p.19)"),
                   gyro=dict(nd=0.007, page=10), accel=dict(nd=180, page=8, note="typ (최대 300), ±8 g"),
                   gfs=(2000, 9), gbits=(16, 2), afs=(16, 8, None), abits=(16, 2),
                   gbias=(3, 9, "25 °C, 빠른 오프셋 보정 끔. −40~85 °C도 ±3"),
                   abias=(40, 8, "기판에 납땜한 뒤. 부품 ±25, MSL1 뒤 ±70, 수명 ±150 mg")),
    # 융합 모드(100 Hz 출력)의 자이로 대역 32 Hz(p.28). 범위는 규칙대로 ±16 g(융합 모드는 ±4 g 고정). 오프셋은 typ
    "BNO055": dict(name="Bosch BNO055", pdf="BNO055_bosch.pdf",
                   rate_note="융합 출력 100 Hz (p.33)",
                   bw=(32.0, "spec", 28, "융합 모드 자이로 대역 (가속 62.5 Hz)"),
                   gyro=dict(nd=0.014, page=15, note="rms 0.1 °/s (47 Hz) 옆 괄호 값"),
                   accel=dict(nd=150, page=15, note="typ (최대 190), ±2 g"),
                   gfs=(2000, 15), gbits=(16, 28), afs=(16, 14, "융합 모드는 ±4 g로 고정 (p.28)"), abits=(14, 28),
                   gbias=(1, 15, "typ, 최소·최대 ∓3 °/s"), abias=(80, 14, "typ, 수명 동안, 최소·최대 ∓150 mg")),
    # CEVA 문서에 원시 센서 잡음 없음(BMF055 규격서로 넘김, p.48) -> 같은 Bosch 센서 묶음 BNO055 값으로 가정
    "BNO085": dict(name="CEVA BNO085", pdf="BNO08x_ceva.pdf",
                   bw=(40.0, "assumed", None, "규격서에 필터 대역 없음 (지연만: 100 Hz에서 6.6 ms, p.50)"),
                   gyro=dict(nd=0.014, from_=("BNO055_bosch.pdf", 15, "BNO055")),
                   accel=dict(nd=150, from_=("BNO055_bosch.pdf", 15, "BNO055")),
                   gfs=(2000, 48), gbits=(16, 7), afs=(8, 48, "SH-2가 ±8 g로 설정 (16 g 없음)"), abits=(12, 7),
                   gbias=None, abias=None),
    "BNO086": dict(name="CEVA BNO086", pdf="BNO08x_ceva.pdf",
                   bw=(40.0, "assumed", None, "규격서에 필터 대역 없음 (지연만: 100 Hz에서 6.6 ms, p.50)"),
                   gyro=dict(nd=0.014, from_=("BNO055_bosch.pdf", 15, "BNO055")),
                   accel=dict(nd=150, from_=("BNO055_bosch.pdf", 15, "BNO055")),
                   gfs=(2000, 48), gbits=(16, 7), afs=(8, 48, "SH-2가 ±8 g로 설정 (16 g 없음)"),
                   abits=(14, 1, "'14-bit accelerometer fusion' (BNO085는 12비트)"), gbias=None, abias=None),
    # ODR 100 Hz의 자이로 대역은 12 / 32 Hz 두 가지(p.39): 넓은 32 Hz. 16 g 단계가 없어 최대 24 g. 가속 잡음은 X·Y
    "BMI088": dict(name="Bosch BMI088", pdf="BMI088_bosch.pdf",
                   bw=(32.0, "spec", 39, "자이로 gyro_bw 0x07 (ODR 100 Hz; 0x05면 12 Hz). 가속 ODR 100 Hz 보통 모드는 40 Hz (p.16)"),
                   gyro=dict(nd=0.014, page=10), accel=dict(nd=160, page=9, note="X·Y 축 (Z 190), ±3 g"),
                   gfs=(2000, 10), gbits=(16, 15), afs=(24, 9, "16 g 단계 없음 (3/6/12/24 g): 최대"), abits=(16, 15),
                   gbias=(1, 10, "typ, 25 °C"), abias=(20, 9, "typ, ±6 g, 25 °C")),
    # DLPF 표는 레지스터 맵 문서(안 읽음) -> 40 Hz 가정. 가속 오프셋은 X·Y(차가 쓰는 축)
    "MPU-6050": dict(name="TDK InvenSense MPU-6050", pdf="MPU-6000-6050_rev3.4_mirror-penn.pdf",
                     bw=(40.0, "assumed", None, "DLPF 표는 레지스터 맵 문서(안 읽음). 규격서는 5~256 Hz 범위만 (p.12)"),
                     gyro=dict(nd=0.005, page=12), accel=dict(nd=400, page=13),
                     gfs=(2000, 12), gbits=(16, 12), afs=(16, 13, None), abits=(16, 12),
                     gbias=(20, 12, "초기 공차, 온도 변화로 ±20 더"), abias=(50, 13, "X·Y 초기 공차, Z는 ±80 mg")),
    "MPU-9250": dict(name="TDK InvenSense MPU-9250", pdf="MPU-9250_rev1.1_mirror-xdevs.pdf",
                     bw=(40.0, "assumed", None, "DLPF 표는 레지스터 맵 문서(안 읽음). 규격서는 5~250 Hz 범위만 (p.8)"),
                     gyro=dict(nd=0.01, page=8), accel=dict(nd=300, page=9),
                     gfs=(2000, 8), gbits=(16, 8), afs=(16, 9, None), abits=(16, 8),
                     gbias=(5, 8, "초기, −40~85 °C에서 ±30"), abias=(60, 9, "X·Y 초기, Z는 ±80 mg")),
    # DLPF 차단이 ODR과 따로 정해져(p.60) ~100 Hz ODR의 짝이 없음 -> 40 Hz 가정. 오프셋은 기판 값
    "ICM-20948": dict(name="TDK InvenSense ICM-20948", pdf="ICM-20948_v1.3_mirror-sparkfun.pdf",
                      bw=(40.0, "assumed", None, "DLPF 차단(196.6~5.7 Hz, p.60)이 ODR과 따로 정해짐: ~100 Hz ODR 짝 없음"),
                      gyro=dict(nd=0.015, page=11), accel=dict(nd=230, page=12),
                      gfs=(2000, 11), gbits=(16, 11), afs=(16, 12, None), abits=(16, 11),
                      gbias=(5, 11, "부품 초기"), abias=(50, 12, "기판, 부품은 ±25 mg")),
    # ODR 100 Hz 줄의 FILT_BW 0(1차) 대역 49.8 Hz(p.30). 가속 잡음은 X·Y
    "ICM-42688-P": dict(name="TDK InvenSense ICM-42688-P", pdf="ICM-42688-P_rev1.2_mirror-chipdip.pdf",
                        bw=(49.8, "spec", 30, "ODR 100 Hz, UI 필터 1차·FILT_BW 0의 3 dB 대역"),
                        gyro=dict(nd=0.0028, page=11), accel=dict(nd=65, page=12, note="X·Y (Z 70)"),
                        gfs=(2000, 11), gbits=(16, 11, "16비트 ADC (FIFO 20비트)"), afs=(16, 12, None), abits=(16, 11),
                        gbias=(0.5, 11, "기판"), abias=(20, 12, "기판")),
    # 어긋남: 잡음 밀도 -> PDF(2019.A) 값. 규격 대역 255/324 Hz는 센서 자체 값이라 100 Hz 출력엔 40 Hz 가정. 비트 수 없음
    "MTi-3 AHRS (MTi 1-series module)": dict(
        name="Xsens MTi-3 AHRS", pdf="MTi-1-series_rev2019A.pdf",
        bw=(40.0, "assumed", None, "규격 −3 dB 자이로 255 Hz·가속 324 Hz(Z 262)는 센서 자체 대역 (p.10~11): 100 Hz 출력과 짝 아님"),
        gyro=dict(nd=0.007, page=10, note="YAML 0.003 vs PDF 0.007 °/s/√Hz (p.10; 0.003은 2026 제품 페이지)"),
        accel=dict(nd=120, page=11, note="YAML 70 vs PDF 120 µg/√Hz (p.11; 70은 2026 제품 페이지)"),
        gfs=(2000, 10), gbits=(16, None), afs=(16, 11, None), abits=(16, None), gbias=None, abias=None,
        weight=(0.6, 32, None)),
    "MTi-1 IMU (MTi 1-series module)": dict(
        name="Xsens MTi-1 IMU", pdf="MTi-1-series_rev2019A.pdf",
        bw=(40.0, "assumed", None, "규격 −3 dB 자이로 255 Hz·가속 324 Hz(Z 262)는 센서 자체 대역 (p.10~11): 100 Hz 출력과 짝 아님"),
        gyro=dict(nd=0.007, page=10, note="YAML 0.003 vs PDF 0.007 °/s/√Hz (p.10; 0.003은 2026 제품 페이지)"),
        accel=dict(nd=120, page=11, note="YAML 70 vs PDF 120 µg/√Hz (p.11; 70은 2026 제품 페이지)"),
        gfs=(2000, 10), gbits=(16, None), afs=(16, 11, None), abits=(16, None), gbias=None, abias=None,
        weight=(0.6, 32, None)),
    # 규격 대역 265/230 Hz는 센서 자체 값 -> 40 Hz 가정. 무게는 SMD
    "VN-100 (SMD and Rugged)": dict(
        name="VectorNav VN-100", pdf="VN-100_product-brief.pdf",
        bw=(40.0, "assumed", None, "규격 대역 자이로 265 Hz·가속 230 Hz (p.2): 100 Hz 출력과 짝 아님"),
        gyro=dict(nd=0.0035, page=2), accel=dict(nd=140, page=2),
        gfs=(2000, 2), gbits=(16, None), afs=(16, 2, None), abits=(16, None), gbias=None, abias=None,
        weight=(3.5, 2, "SMD (Rugged 15 g)")),
    # partial: 자이로 밀도는 YAML이 비웠지만 PDF에 8.5 °/h/√Hz(= ARW 0.14 °/√h와 맞음) -> 환산해 씀. ±2000 °/s 없음 -> 1000
    "3DM-CV7 series (AR / AHRS / INS; 3DM-CV7-AHRS is the 9-axis variant)": dict(
        name="MicroStrain 3DM-CV7", pdf="3DM-CV7-AR_mirror-metromatics.pdf",
        bw=(40.0, "assumed", None, "규격서에 대역 숫자 없음 ('Low latency'만, p.1)"),
        gyro=dict(nd=8.5 / 3600, page=2, field="gyro_noise_density_raw",
                  note="규격 8.5 °/h/√Hz = 0.00236 °/s/√Hz (각 랜덤 워크 0.14 °/√h = 0.00233과 맞음). YAML은 비어 있음"),
        accel=dict(nd=30, page=2),
        gfs=(1000, 2, "±2000 °/s 없음 (250/500/1000): 최대"), gbits=(16, None), afs=(16, 2, None), abits=(16, None),
        gbias=(0.004, 2, "켤 때마다의 치우침, 온도 범위에서 0.03 °/s"),
        abias=(0.040, 2, "켤 때마다의 치우침 40 µg, 온도 범위에서 0.75 mg"),
        weight=(8.3, 2, None)),
    # 잡음 밀도 없음: rms(대역 100 Hz)의 큰 쪽을 √(40/100)로. 오프셋도 범위의 큰 쪽
    "WT901C-TTL": dict(
        name="WitMotion WT901C-TTL", pdf="WT901_amazon-hosted.pdf",
        bw=(40.0, "assumed", None, "대역 5~256 Hz를 고름 (p.7): ~100 Hz 출력과 짝 없음"),
        gyro=dict(rms=0.07, rms_bw=100.0, page=7, field="gyro_rms_noise_raw", note="잡음 밀도 없음: rms 0.028~0.07 °/s의 큰 쪽"),
        accel=dict(rms=1.0, rms_bw=100.0, page=7, field="accel_rms_noise_raw", note="잡음 밀도 없음: rms 0.75~1 mg의 큰 쪽"),
        gfs=(2000, 7), gbits=(16, 7, "규격 0.061 °/s/LSB"), afs=(16, 7, None), abits=(16, 7, "규격 0.0005 g/LSB"),
        gbias=(1, 7, "정지 영점 ±0.5~1 °/s의 큰 쪽"), abias=(40, 7, "정지 영점 ±20~40 mg의 큰 쪽"),
        weight=(13, 11, "±1 g")),
    # 100 Hz 단계가 없음(자이로 200/400 Hz) -> 200 Hz(Intel 표). Intel에 잡음 없음 -> 칩(BMI055) 규격서 값으로 가정
    "D435i IMU (BMI055 version, Intel datasheet Table 4-25)": dict(
        name="Intel RealSense D435i 내장 (BMI055)", pdf="RealSense-D400_Mar-2026.pdf",
        rate=(200.0, "spec", 94, "100 Hz 단계 없음: 자이로 200/400 Hz 중 낮은 쪽 (가속 62.5/250 Hz)"),
        bw=(80.0, "assumed", None, "규격서에 대역 없음: ODR 200 Hz / 2.5"),
        gyro=dict(nd=0.014, from_=("BMI055_BST-BMI055-DS000_mirror-chipsmall.pdf", 16, "칩 BMI055 (Intel p.69: K38179-100)")),
        accel=dict(nd=150, from_=("BMI055_BST-BMI055-DS000_mirror-chipsmall.pdf", 14, "칩 BMI055 (Intel p.69: K38179-100)")),
        gfs=(1000, 94, "Intel 설정 ±1000 °/s"),
        gbits=(16, ("BMI055_BST-BMI055-DS000_mirror-chipsmall.pdf", 3), "칩 BMI055 (Intel p.69)"),
        afs=(4, 94, "Intel 설정 ±4 g"),
        abits=(12, ("BMI055_BST-BMI055-DS000_mirror-chipsmall.pdf", 3), "칩 BMI055 (Intel p.69)"), gbias=None, abias=None),
    # BMI085 규격서 없음 -> 잡음은 같은 Bosch 계열 BMI088 값, 비트는 16 가정
    "D435i IMU (BMI085 version, Intel datasheet Table 4-26)": dict(
        name="Intel RealSense D435i 내장 (BMI085)", pdf="RealSense-D400_Mar-2026.pdf",
        rate=(200.0, "spec", 95, "100 Hz 단계 없음: 자이로 200/400 Hz 중 낮은 쪽 (가속 100/200 Hz)"),
        bw=(80.0, "assumed", None, "규격서에 대역 없음: ODR 200 Hz / 2.5"),
        gyro=dict(nd=0.014, from_=("BMI088_bosch.pdf", 10, "같은 Bosch 계열 BMI088 (BMI085 규격서 없음)")),
        accel=dict(nd=160, from_=("BMI088_bosch.pdf", 9, "같은 Bosch 계열 BMI088 X·Y (BMI085 규격서 없음)")),
        gfs=(1000, 95, "Intel 설정 ±1000 °/s"), gbits=(16, None), afs=(4, 95, "Intel 설정 ±4 g"), abits=(16, None),
        gbias=None, abias=None),
    # 자이로 대역 목록(12~230 Hz)과 출력 주기 목록(100~2000 Hz)이 따로 적혀 짝이 없음 -> 40 Hz 가정
    "BMI055": dict(name="Bosch BMI055", pdf="BMI055_BST-BMI055-DS000_mirror-chipsmall.pdf",
                   bw=(40.0, "assumed", None, "자이로 대역(12~230 Hz)과 출력 주기(100~2000 Hz)가 따로 적혀 짝이 없음 (p.17)"),
                   gyro=dict(nd=0.014, page=16, note="rms 0.1 °/s (47 Hz) 옆 괄호 값"),
                   accel=dict(nd=150, page=14, note="±2 g"),
                   gfs=(2000, 15), gbits=(16, 3), afs=(16, 13, None), abits=(12, 3),
                   gbias=(1, 16, "25 °C, 오프셋 보정 끔"), abias=(70, 14, "수명 동안, ±2 g")),
}
SKIP_IMU = "VESC 6 family built-in IMU (Mk1..Mk6; HD60/HD75; EDU) - chip map only"


# ---------------------------------------------------------------------------------------------- 도우미
def load_params():
    """params.py 파일 하나만 읽음(f1sim 패키지 __init__의 torch를 피함)."""
    spec = importlib.util.spec_from_file_location("_f1sim_params_only", PARAMS)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m.LidarParams(), m.ImuParams()


def q(v, u, src, ref, status=None, note=None, rng=None):
    d = {"v": v, "u": u, "src": src}
    if status:
        d["status"] = status
    if rng is not None:
        d["range"] = [float(rng[0]), float(rng[1])]
    d["ref"] = ref
    if note:
        d["note"] = note
    return d


def sig(x, n=4):
    return float(f"{x:.{n}g}")


def nnls2(rows, y):
    """두 계수 c1, c2 >= 0으로 Σ(c1·a + c2·b − y)² 최소(활성 집합을 다 따져 봄)."""
    s11 = sum(a * a for a, _ in rows)
    s22 = sum(b * b for _, b in rows)
    s12 = sum(a * b for a, b in rows)
    t1 = sum(a * t for (a, _), t in zip(rows, y))
    t2 = sum(b * t for (_, b), t in zip(rows, y))
    cands = [(0.0, 0.0)]
    det = s11 * s22 - s12 * s12
    if abs(det) > 1e-15:
        c1, c2 = (t1 * s22 - t2 * s12) / det, (s11 * t2 - s12 * t1) / det
        if c1 >= 0 and c2 >= 0:
            cands.append((c1, c2))
    if s11 > 0:
        cands.append((max(t1 / s11, 0.0), 0.0))
    if s22 > 0:
        cands.append((0.0, max(t2 / s22, 0.0)))
    return min(cands, key=lambda c: sum((c[0] * a + c[1] * b - t) ** 2 for (a, b), t in zip(rows, y)))


def band_sigma(r, val, how):
    return {"pct2": val / 100 * r / 2, "pct1": val / 100 * r, "mm2": val / 1000 / 2, "mm1": val / 1000}[how]


def band_word(r_end, val, how):
    return {"pct2": f"≤{r_end:g} m {val:g} %를 2σ로", "pct1": f"≤{r_end:g} m {val:g} %(1σ) 그대로",
            "mm2": f"≤{r_end:g} m ±{val:g} mm를 2σ로", "mm1": f"≤{r_end:g} m STD {val:g} mm 그대로"}[how]


def first(x, default=None):
    return x[0] if isinstance(x, list) and x else (x if x is not None else default)


# ---------------------------------------------------------------------------------------------- 2D LiDAR
def build_lidar(model, e, ver, spec, car, lp):
    verdict = ver["verdict"]
    vf = ver.get("fields") or {}
    pdf, url = spec.get("pdf"), spec.get("url") or first(e.get("source"), "")

    def stat(key, force=None):
        if verdict == "no_pdf":
            return "unverified"
        f = vf.get(key)
        if verdict in ("partial", "mismatch") and (f is None or f.get("status") == "not_in_pdf"):
            return "unverified"
        return None

    def ref(key):
        f = vf.get(key)
        if pdf and f and f.get("page") and f.get("status") in ("match", "mismatch", "not_in_yaml"):
            return f"{pdf} p.{f['page']}"
        return url

    fov_deg = float(e["fov_deg"])
    part = {"name": spec["name"], "principle": spec["principle"], "verdict": verdict, "pdf": pdf}
    if spec.get("note"):
        part["note"] = spec["note"]
    w = e.get("weight_g")
    wst = stat("weight_g") or (None if w is not None else "not_identified")
    wf = vf.get("weight_g") or {}
    wref = f"{pdf} p.{wf['page']}" if (w is None and pdf and wf.get("page")) else ref("weight_g")   # 'TBD'가 찍힌 쪽
    part["weight"] = q(None if w is None else round(float(w) / 1000, 4), "kg", "spec", wref, wst, spec.get("weight_note"))
    vals = {}
    if spec.get("car"):                                   # 이 차의 센서: 실측이 이김
        cl = car["lidar"]
        for k in ("fov", "beams", "rate", "range_max"):
            vals[k] = dict(cl[k])
        vals["range_min"] = q(float(e["range_min_m"]), "m", "spec", ref("range_min_m"), stat("range_min_m"),
                              "규격 0.06~10 m (흰 켄트지)")
        vals["noise"] = dict(cl["noise"])
        # 기본 차(cars.default_car_doc)와 같은 출처: params.py의 측정(정지 스캔 5700장, 빔마다 MAD의 거리 기울기 0.99 mm/m)
        vals["noise_rel"] = q(float(lp.noise_std_rel), "-", "measured", "f1sim/f1sim/params.py LidarParams.noise_std_rel (빔마다 MAD의 거리 기울기)",
                              None, "빔마다 MAD의 거리 기울기 0.99 mm/m, 95 % 구간 0~2.2")
        vals["noise_quad"] = q(float(lp.noise_std_quad), "1/m", "assumed", "f1sim/f1sim/params.py LidarParams.noise_std_quad",
                               "not_identified", "ToF: 거리² 잡음 없음 (params.py 기본값 0)")
        vals["occlusion"] = {"v": [], "u": "rad", "src": "spec", "ref": "270° 시야: 뒤 90°는 보지 않음"}
        part["values"] = {k: vals[k] for k in LIDAR_KEYS}
        return part

    vals["fov"] = q(round(fov_deg * D2R, 8), "rad", "spec", ref("fov_deg"), stat("fov_deg"), f"{fov_deg:g}°")
    # 주기
    if spec.get("rate"):
        rate, rnote = spec["rate"]
    else:
        rate, rnote = float(e["scan_rate_hz"]["default"]), None
    vals_rate = q(float(rate), "Hz", "spec", ref("scan_rate_hz"), stat("scan_rate_hz"), rnote)
    # 빔(한 바퀴 점 수)
    b = spec["beams"]
    worst = lambda *s: "unverified" if "unverified" in s else None
    if b[0] == "printed":
        n = b[1] if len(b) > 1 else float(e["points_per_scan"])
        vals["beams"] = q(float(n), "-", "spec", ref("points_per_scan"), stat("points_per_scan"), b[2] if len(b) > 2 else None)
    elif b[0] == "calc":
        sr = float(spec.get("sample_rate") or e["sample_rate_hz"])
        vals["beams"] = q(float(round(sr / rate)), "-", "spec", ref("sample_rate_hz"),
                          worst(stat("sample_rate_hz"), stat("scan_rate_hz")), f"계산: 샘플 {sr:g} Hz / 주기 {rate:g} Hz")
    else:
        res = b[1]
        note = f"계산: {fov_deg:g}° / {res:.4g}° + 1 (양 끝 포함)" + (f". {b[2]}" if len(b) > 2 else "")
        vals["beams"] = q(float(round(fov_deg / res) + 1), "-", "spec", ref("angular_resolution_deg"),
                          worst(stat("fov_deg"), stat("angular_resolution_deg")), note)
    vals["rate"] = vals_rate
    rmax = float(e["range_max_m"])
    vals["range_max"] = q(rmax, "m", "spec", ref("range_max_m"), stat("range_max_m"), spec.get("range_note"))
    rm = spec.get("range_min")
    rmin = rm[0] if rm and rm[0] is not None else float(e["range_min_m"])
    vals["range_min"] = q(float(rmin), "m", "spec", ref("range_min_m"), stat("range_min_m"), rm[1] if rm else None)

    # 잡음: 바닥 noise + noise_rel·r + noise_quad·r²
    ns = spec["noise"]
    kind = ns["kind"]
    floor = rel = quad = 0.0
    if kind == "half":
        floor = ns["x"] / 1000 / 2
        conv = f"가정: {ns['word']}를 2σ로 봄 → σ {ns['x'] / 2:g} mm, 거리와 무관"
    elif kind == "sigma":
        floor = ns["x"] / 1000
        conv = f"{ns['word']}를 σ로 그대로, 거리와 무관"
    elif kind == "pct":
        rel = ns["pct"] / 100 / (1 if ns["stat"] else 2)
        conv = (f"{ns['word']}를 1σ로 그대로" if ns["stat"] else
                f"가정: {ns['word']}를 2σ로 봄 → 거리의 {ns['pct'] / 2:g} %") + ", 거리² 항 0"
    else:
        pts = [(min(float(r), rmax), band_sigma(min(float(r), rmax), val, how)) for r, val, how in ns["bands"]]
        if kind == "fit_tri":
            rel, quad = nnls2([(r, r * r) for r, _ in pts], [s for _, s in pts])
            form = "σ = a·r + b·r² 최소제곱(a, b ≥ 0)"
        else:
            floor, rel = nnls2([(1.0, r) for r, _ in pts], [s for _, s in pts])
            form = "σ = c + a·r 최소제곱(c, a ≥ 0)"
        words = ", ".join(band_word(r, val, how) for r, val, how in ns["bands"])
        pstr = "·".join(f"({r:g} m, {s * 1000:.3g} mm)" for r, s in pts)
        conv = ("가정: " if any(h.endswith("2") for _, _, h in ns["bands"]) else "") + f"{words} → 띠 끝점 {pstr}에 {form}"
    if ns.get("extra"):
        conv += f". {ns['extra']}"
    nst = "not_identified" if ns.get("verified") else ("unverified" if ns.get("unverified") or stat("accuracy") else
                                                         "not_identified")
    af = vf.get("accuracy") or {}
    if ns.get("acc_ref") == "url":
        base = url
    elif ns.get("verified") and pdf and af.get("page"):       # PDF에 있는 부분만 씀(TiM551): 그 쪽을 출처로
        base = f"{pdf} p.{af['page']}"
    else:
        base = ref("accuracy")
    text = ns.get("text")
    if text is None:
        f = vf.get("accuracy") or {}
        text = f.get("pdf") if f.get("status") in ("match", "mismatch") else None
        text = text or e.get("accuracy_raw")
    nref = f'{base}: "{text}"'
    vals["noise"] = q(sig(floor), "m", "spec", nref, nst, conv)
    vals["noise_rel"] = q(sig(rel), "-", "spec", nref, nst, conv)
    vals["noise_quad"] = q(sig(quad), "1/m", "spec", nref, nst, conv)
    if fov_deg >= 359.9:
        vals["occlusion"] = q([list(x) for x in REAR_90], "rad", "assumed", REAR_90_REF, stat("fov_deg") or "not_identified")
    else:
        vals["occlusion"] = q([], "rad", "spec", f"{fov_deg:g}° 시야: 뒤 {360 - fov_deg:g}°는 보지 않음", stat("fov_deg"))
    part["values"] = {k: vals[k] for k in LIDAR_KEYS}
    return part


# ---------------------------------------------------------------------------------------------- IMU
def imu_text(ver_f, yaml_e, field, raw):
    f = ver_f.get(field) or {}
    t = f.get("pdf")
    if t is None or str(t).startswith("same"):           # 대조 파일이 'same (...)'이라 적은 것: PM 목록의 원문
        t = yaml_e.get(raw) or yaml_e.get(field)
    return t


def bias_q(b, unit, pdf, page_text, what):
    if b is None:
        return q(None, unit, "assumed", f"{pdf}: 영점 오프셋 없음", "not_applied", "규격서에 없음. 표시만(시뮬에 아직 없음)")
    x, page, note = b
    if unit == "rad/s":
        xs, s = x * D2R, f"±{x:g} °/s"
    else:
        xs, s = x / 1000 * G, f"±{x:g} mg"
    return q(0.0, unit, "spec", f'{pdf} p.{page}: "{page_text}"', "not_applied",
             f"영점 오프셋 {s}" + (f": {note}" if note else "") + ". 표시만(시뮬에 아직 없음)", rng=[-sig(xs), sig(xs)])


def build_imu(model, e, ver, spec):
    vf = ver.get("fields") or {}
    pdf = spec["pdf"]
    part = {"name": spec["name"], "verdict": ver["verdict"], "pdf": pdf}
    if spec.get("weight"):
        wv, wp, wn = spec["weight"]
        part["weight"] = q(round(wv / 1000, 6), "kg", "spec", f"{pdf} p.{wp}", None, wn)
    vals = {}
    if spec.get("rate"):
        rv, rs, rp, rn = spec["rate"]
        vals["rate"] = q(rv, "Hz", rs, f"{pdf} p.{rp}", None, rn)
    else:
        vals["rate"] = q(100.0, "Hz", "assumed", "가정", None,
                         "드라이버 출력 주기: 가정" + (f". {spec['rate_note']}" if spec.get("rate_note") else ""))
    bw, bsrc, bpage, bnote = spec["bw"]
    vals["bandwidth"] = q(bw, "Hz", bsrc, f"{pdf} p.{bpage}" if bpage else "가정: 출력 주기 / 2.5",
                          None if bsrc == "spec" else "not_identified", bnote)
    for ch, unit, key, field, raw in (("gyro", "rad/s", "gyro_noise", "gyro_noise_density_dps_per_sqrtHz", "gyro_noise_density_raw"),
                                      ("accel", "m/s^2", "accel_noise", "accel_noise_density_ug_per_sqrtHz",
                                       "accel_noise_density_raw")):
        c = spec[ch]
        if "rms" in c:                                     # rms가 찍힌 대역에서 우리 대역으로
            rms = c["rms"] * (D2R if ch == "gyro" else G / 1000)
            v = rms * math.sqrt(bw / c["rms_bw"])
            word = f"{c['rms']:g} {'°/s' if ch == 'gyro' else 'mg'} rms (대역 {c['rms_bw']:g} Hz) × √({bw:g}/{c['rms_bw']:g})"
        else:
            dens = c["nd"] * (D2R if ch == "gyro" else 1e-6 * G)
            v = dens * math.sqrt(bw)
            if ch == "gyro":
                word = f"잡음 밀도 {c['nd']:.4g} °/s/√Hz × √{bw:g} Hz = {c['nd'] * math.sqrt(bw):.3g} °/s rms"
            else:
                word = f"잡음 밀도 {c['nd']:g} µg/√Hz × √{bw:g} Hz = {c['nd'] * math.sqrt(bw) / 1000:.3g} mg rms (g = 9.80665)"
        if c.get("from_"):
            fp, fpage, who = c["from_"]
            vals[key] = q(sig(v), unit, "assumed", f"가정: {fp} p.{fpage} ({who})", "not_identified",
                          f"규격서에 잡음 없음 -- {who} 값으로 가정. {word}")
        else:
            text = imu_text(vf, e, c.get("field", field), raw)
            vals[key] = q(sig(v), unit, "spec", f'{pdf} p.{c["page"]}: "{text}"', None,
                          word + (f". {c['note']}" if c.get("note") else ""))
    afs, apage, anote = spec["afs"]
    vals["accel_range"] = q(round(afs * G, 4), "m/s^2", "spec", f"{pdf} p.{apage}", None,
                            f"±{afs:g} g" + (f". {anote}" if anote else ""))

    def quant(fs_bits, fs, unit_word, scale, unit):
        bits, where = fs_bits[0], fs_bits[1]
        extra = fs_bits[2] if len(fs_bits) > 2 else None
        v = 2 * fs / 2 ** bits * scale
        word = f"±{fs:g} {unit_word}, {bits}비트: {2 * fs:g}/{2 ** bits} {unit_word}"
        if where is None:
            return q(sig(v), unit, "assumed", "가정: 16비트", "not_identified", f"규격서에 비트 수 없음 -- 16비트로 가정. {word}")
        r = f"{where[0]} p.{where[1]}" if isinstance(where, tuple) else f"{pdf} p.{where}"
        return q(sig(v), unit, "spec", r, None, word + (f". {extra}" if extra else ""))

    gfs = spec["gfs"]
    vals["quant_gyro"] = quant(spec["gbits"], gfs[0], "°/s", D2R, "rad/s")
    vals["quant_gyro"]["note"] += f". 범위 ±{gfs[0]:g} °/s: {pdf} p.{gfs[1]}" + (f" ({gfs[2]})" if len(gfs) > 2 else "")
    vals["quant_accel"] = quant(spec["abits"], afs, "g", G, "m/s^2")
    vals["gyro_bias"] = bias_q(spec["gbias"], "rad/s", pdf, imu_text(vf, e, "gyro_zero_rate_offset_raw",
                                                                    "gyro_zero_rate_offset_raw"), "gyro")
    vals["accel_bias"] = bias_q(spec["abias"], "m/s^2", pdf, imu_text(vf, e, "accel_offset_raw", "accel_offset_raw"), "accel")
    part["values"] = {k: vals[k] for k in IMU_KEYS}
    return part


def build_vesc(bmi_e, bmi_ver, car, ip):
    """이 차의 IMU: 주기·잡음은 실차 측정, 대역·범위·양자화는 params.py, 오프셋은 BMI160 규격서."""
    par = "f1sim/f1sim/params.py"
    b = IMUS["BMI160"]
    vf = bmi_ver.get("fields") or {}
    vals = {
        "rate": dict(car["imu"]["rate"]),
        "gyro_noise": q(float(ip.gyro_noise), "rad/s", "measured", f"{par} ImuParams.gyro_noise (실차 측정)", "measured",
                        "멈춘 구간, 자이로 멀쩡한 bag 12개 (축별 0.0025 / 0.0043 / 0.0021)"),
        "accel_noise": q(float(ip.accel_noise), "m/s^2", "measured", f"{par} ImuParams.accel_noise (실차 측정)", "measured",
                         "멈춘 구간 bag 17개의 std(diff)/√2 (백색 성분)"),
        "bandwidth": q(float(ip.bandwidth), "Hz", "spec", f"{par} ImuParams.bandwidth (BMI160 ~ODR/2.5)", None,
                       "BMI160 ODR 100 Hz 자이로 차단 39.9 Hz (BMI160_bosch.pdf p.21)와 같음"),
        "accel_range": q(round(float(ip.accel_range), 4), "m/s^2", "spec", f"{par} ImuParams.accel_range (±16 g)"),
        "quant_gyro": q(float(ip.quant_gyro), "rad/s", "spec", f"{par} ImuParams.quant_gyro (±2000 °/s, 16 bit)"),
        "quant_accel": q(float(ip.quant_accel), "m/s^2", "spec", f"{par} ImuParams.quant_accel (±16 g, 16 bit)"),
        "gyro_bias": bias_q(b["gbias"], "rad/s", b["pdf"], imu_text(vf, bmi_e, "gyro_zero_rate_offset_raw",
                                                                    "gyro_zero_rate_offset_raw"), "gyro"),
        "accel_bias": bias_q(b["abias"], "m/s^2", b["pdf"], imu_text(vf, bmi_e, "accel_offset_raw", "accel_offset_raw"), "accel"),
    }
    return {"name": "VESC 6 내장 (BMI160)", "verdict": bmi_ver["verdict"], "pdf": b["pdf"],
            "note": "칩 이름은 VESC 펌웨어 hwconf(vedderb/bldc 8264240: Mk4~Mk6 = BMI160)에서 -- 규격서 아님. 주기·잡음은 실차 측정, "
                    "verdict는 BMI160 규격서 대조",
            "values": {k: vals[k] for k in IMU_KEYS}}


# ---------------------------------------------------------------------------------------------- 쓰기·검사
def check(path, kind):
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    keys = LIDAR_KEYS if kind == "lidar" else IMU_KEYS
    assert d["schema"] == "tenth.parts/1" and d["kind"] == kind, path
    names, n = set(), 0
    for p in d["parts"]:
        assert p["name"] not in names, p["name"]
        names.add(p["name"])
        assert tuple(p["values"]) == keys, (p["name"], tuple(p["values"]))
        dicts = list(p["values"].items()) + ([("weight", p["weight"])] if "weight" in p else [])
        for k, qd in dicts:
            for need in ("v", "u", "src", "ref"):
                assert need in qd, (p["name"], k, need)
            assert qd["src"] in SRCS, (p["name"], k, qd["src"])
            assert qd.get("status") in (None,) + STATUSES, (p["name"], k, qd.get("status"))
            assert qd["ref"], (p["name"], k)
            n += 1
        # 시뮬에 들어가는 값(cars.compose)은 숫자여야 함: 빔은 정수, 양자화는 0보다 커야(0이면 imu.py가 0으로 나눔)
        for k, qd in p["values"].items():
            v = qd["v"]
            if k == "occlusion":
                assert isinstance(v, list) and all(len(x) == 2 for x in v), (p["name"], k)
            elif k in ("gyro_bias", "accel_bias"):
                assert v is None or (v == 0.0 and len(qd.get("range") or []) == 2), (p["name"], k)
            else:
                assert isinstance(v, (int, float)) and not isinstance(v, bool), (p["name"], k, v)
        if kind == "lidar":
            assert float(p["values"]["beams"]["v"]).is_integer(), p["name"]
        else:
            assert p["values"]["quant_gyro"]["v"] > 0 and p["values"]["quant_accel"]["v"] > 0, p["name"]
    return d, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="쓰지 않고 있는 파일만 검사")
    a = ap.parse_args()
    out_l, out_i = os.path.join(OUT_DIR, "lidars.parts.yaml"), os.path.join(OUT_DIR, "imus.parts.yaml")
    if not a.check:
        with open(os.path.join(PM_DIR, "lidars.yaml"), encoding="utf-8") as f:
            lidars = yaml.safe_load(f)
        with open(os.path.join(PM_DIR, "imus.yaml"), encoding="utf-8") as f:
            imus = yaml.safe_load(f)
        with open(VERIFY, encoding="utf-8") as f:
            ver = yaml.safe_load(f)
        with open(CAR, encoding="utf-8") as f:
            car = yaml.safe_load(f)
        lp, ip = load_params()
        vl = {x["model"]: x for x in ver["lidars2d"]}
        vi = {x["model"]: x for x in ver["imus"]}
        missing = [e["model"] for e in lidars if e["model"] not in LIDARS or e["model"] not in vl]
        missing += [e["model"] for e in imus if e["model"] != SKIP_IMU and (e["model"] not in IMUS or e["model"] not in vi)]
        if missing:
            sys.exit(f"고를 것(LIDARS/IMUS) 또는 대조 결과가 없는 모델: {missing}")
        today = datetime.date.today().isoformat()
        src_note = (f"{SCRIPT}가 PM 센서 목록(docs/pm/sensors-2026-11-29/{{}}.yaml, SOURCES.md)과 규격서 대조"
                    f"(docs/pm/sim-m6-2026-11-29/verify_sensors.yaml)에서 만듦, {today}")
        lparts = [build_lidar(e["model"], e, vl[e["model"]], LIDARS[e["model"]], car, lp) for e in lidars]
        ye = {e["model"]: e for e in imus}
        iparts = [build_vesc(ye["BMI160"], vi["BMI160"], car, ip)]
        iparts += [build_imu(e["model"], e, vi[e["model"]], IMUS[e["model"]]) for e in imus if e["model"] != SKIP_IMU]
        os.makedirs(OUT_DIR, exist_ok=True)
        for path, kind, parts, fn in ((out_l, "lidar", lparts, "lidars"), (out_i, "imu", iparts, "imus")):
            doc = {"schema": "tenth.parts/1", "kind": kind, "note": src_note.format(fn), "parts": parts}
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump(doc, f, allow_unicode=True, sort_keys=False, width=120)
    for path, kind in ((out_l, "lidar"), (out_i, "imu")):
        d, n = check(path, kind)
        unv = [p["name"] for p in d["parts"]
               if any((x.get("status") == "unverified") for x in list(p["values"].values()) + [p.get("weight") or {}])]
        print(f"{os.path.relpath(path, ROOT)}: 부품 {len(d['parts'])}개, 값 사전 {n}개 (v/u/src/ref 다 있음)")
        print(f"  미확인 값이 있는 부품: {', '.join(unv) if unv else '없음'}")


if __name__ == "__main__":
    main()
