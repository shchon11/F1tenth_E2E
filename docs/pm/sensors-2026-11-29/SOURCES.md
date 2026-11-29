# SOURCES (2026-11-29)

Downloaded datasheets: /data/tenth/datasheets/ (file name = model; _mirror-<host> = third-party copy of the manufacturer PDF). Never in the repo.

## Hokuyo UST-10LX / UST-10LX-H01
- https://www.hokuyo-aut.jp/search/single.php?serial=167 (official product page spec table, read 2026-11-29; spec PDFs need member login)
- Spec C-42-04077 (2014-06-12) mirror: UST-10LX_mirror-bremen.pdf; C-42-04213 (2016-06-30) mirror: UST-10LX-H01_mirror-inesctec.pdf
- Discrepancy: ambient light 15,000 lx (2014 sheet) vs 80,000 lx (current page, UST-10/20LX); 15,000 lx now listed for -H01. Rotation direction not stated in text (figure only): null.

## from part: slamtec

### SLAMTEC sources
Local files in /data/tenth/datasheets/: RPLIDAR-S1_v1.3_en_mirror-sparkfun, RPLIDAR-C1_v1.0_en_mirror-waveshare, RPLIDAR-C1_v1.1_en_mirror-shopify, RPLIDAR-A2M8_v1.0_en_mirror-sparkfun (A2M7/A2M8 4K), RPLIDAR-A2M8_v2.6_en_mirror-generationrobots (2021-04-02), RPLIDAR-A2M8_v2.5_en_mirror-farnell (2019-10-25), RPLIDAR-A2M12_v1.0_en_mirror-robotshop (2022-04-08), RPLIDAR-A3M1_v1.0_en_mirror-mtender (2018-01-24), RPLIDAR-S3_v1.0_en_mirror-openzeka (2023-07-26), RPLIDAR-S2M1_v2.3_en_mirror-gargantua (2024-05-17), RPLIDAR-A1M8_farnell-3161941_mirror-farnell (product-page printout, spec tables are images).
Product pages (WebFetch): slamtec.com/en/lidar/a1spec, a2spec, a3spec, en/s2/spec, en/s3/spec, en/c1/spec.
bucket-download.slamtec.com is blocked (HTTP 403 for WebFetch; curl denied): official A1M8 v3.0 cn, A3M1 v1.0 cn, S2 v2.0 en, S3 v1.0 cn were not read.
Discrepancies: A3M1 typical scan rate 15 Hz (datasheet table) vs 10 Hz (intro/page); A3M1 temp 0-45 (datasheet) vs 0-40 (page); A2M8 rev2.6 table typ angular res 0.9 vs text 0.45; S2 weight 185 g (datasheet) vs 190 g (page); S2 res 0.1125 (rev2.3) vs 0.12 (v2.0 per snippet, unverified).
A1M8 values come only from the product page (no datasheet read). S1 size not found.
Page accuracy percentages (1%/2%/2.5%) shared by A1/A2/A3 pages, not labelled per model.

## from part: misc2d

### misc2d sources (all files in /data/tenth/datasheets/)
- YDLIDAR X4: YDLIDAR-X4_V2.0_mirror-kamami.pdf (V2.0 2021-07-22, newest used), YDLIDAR-X4_mirror-elecrow.pdf (older 2015-2017). Conflict: angle res 0.48/0.50/0.52 @7Hz (old) vs 0.43/0.50/0.86 @6/7/12Hz (V2.0); currents differ.
- YDLIDAR X4 Pro: YDLIDAR-X4PRO_mirror-akizuki.pdf (V1.1 2024-01-24, DOC#01.13.001700).
- YDLIDAR G4: YDLIDAR-G4_mirror-generationrobots.pdf (01.13.000008, V1.0 2017-12-06). Unverified claim from search summary of a Chinese version: 0.12 m min, 80% reflectivity, 0-50 C (not read).
- YDLIDAR TG15: YDLIDAR-TG15_mirror-soselectronic.pdf (DOC#01.13.005200, rev to 1.3 2021-07-08).
- YDLIDAR TG30: YDLIDAR-TG30_mirror-robotshop.pdf (DOC#01.13.000007, 2015-2019; fetched through WebFetch's saved binary copy of the robotshop URL). Other distributor copies (robu.in, host unreachable here) reportedly differ (interface, min range 0.05 m); not used.
- YDLIDAR T-mini Pro (not Plus): YDLIDAR-T-mini-Pro_V0.2.0_220831_mirror-robu.pdf and YDLIDAR-T-mini-Pro_mirror-generation-robots.pdf (DOC#01.13.005900, BETA V0.2.0 2022-08-31).
- LD06: LDROBOT-LD06_mirror-enacrobotique.pdf (inno-maker branded reprint of LDROBOT datasheet, 2019).
- LD19: LDROBOT-LD19_Datasheet_V1.0_mirror-github-mfkiwl.pdf (V1.0, 2019). V2.5 (botland/core-electronics) blocked by Cloudflare, not read. Also LD19_dev-manual_V2.3_mirror-elecrow.pdf downloaded (not mined). LDROBOT-STL-19P_datasheet_mirror-waveshare.pdf downloaded (different model, not used).
- STL-27L: LDROBOT-STL-27L_V0.3_mirror-ampheo.pdf (V0.3 2022-10-12; weight TBD).
- Hokuyo UST-20LX / -H01: https://www.hokuyo-aut.jp/search/single.php?serial=167 inline table (HTML only; spec PDFs need membership). Local: UST-10LX-20LX_SCIP-spec_C-42-04076_mirror-bremen.pdf (protocol only).
- Hokuyo URG-04LX-UG01: Hokuyo-URG-04LX-UG01_spec_mirror-sensotek.pdf (C-42-3635, 2009-08-20) + product page serial=166. Conflict: range 4000 mm (PDF) vs 5600 mm (page).
- Hokuyo UTM-30LX: product page serial=169 only (no spec PDF obtained; Hokuyo-UTM-30LX-EW_spec_mirror-acroname.pdf is the -EW variant, not used). Weight 370 g with cable.
- SICK TiM551 / TiM571: SICK-TiM551_datasheet.pdf, SICK-TiM571_datasheet.pdf (sick.com direct, stamp 2026-08-04), SICK-TiM55x-57x_opinstr_IM0053143_mirror-generationrobots.pdf (8015886/ZP97 2017-07-27).
- Not a model of this task: TEA.pdf (YDLIDAR TEA, DOC#01.13.005500) was fetched to scratch only.
Unverified across the set: points_per_scan for most, sizes of YDLIDAR (figures only), rotation direction of Hokuyo, power in W (not stated anywhere), Hokuyo UTM-30LX size/ambient/IP.

## from part: imu1

### imu1 sources
Local files in /data/tenth/datasheets/. Fetched with curl; direct TDK/InvenSense hosts (invensense.tdk.com, product.tdk.com) returned HTML/403, so TDK docs are mirrors.

## VESC built-in IMU (map)
- https://github.com/vedderb/bldc (cloned to /tmp/claude-1000/s/w_imu1/bldc, commit 8264240b82ad, 2026-11-25)
- hwconf/trampa/vesc6/hw_60_core.h L360-391: Mk1/Mk3 (not MK4/5/6) -> IMU_DEV_MPU9X50 (comment "MPU9250"), I2C; Mk6 -> BMI160 SPI; Mk4/Mk5 -> BMI160 I2C.
- hw_hd60/hd75, hw_60_75_core, hw_60_100_core, hw_100_250, 100_250_MKIII, vesc_edu: IMU_DEV_BMI160. 75_300_MKIV: IMU_DEV_LSM6DS3 (ST, not covered).
- Unverified: any vesc-project.com statement naming the chip (search did not surface one); Mk2 board (no hw_60_mk2.h in repo).

## BMI160 - BMI088 - BNO055 (Bosch Sensortec official PDFs)
- BMI160_bosch.pdf: BST-BMI160-DS000-09 Rev 1.0, Nov 2020. https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmi160-ds000.pdf
- BMI088_bosch.pdf: BST-BMI088-DS000-19 Rev 1.9, Jan 2024. .../bst-bmi088-ds001.pdf
- BNO055_bosch.pdf: BST-BNO055-DS000-18 Rev 1.8, Oct 2021. .../bst-bno055-ds000.pdf
- BNO055 gyro noise density 0.014 dps/sqrtHz appears only as parenthetical next to 0.1 dps rms (BW 47 Hz); BMI088 same.

## BNO085 / BNO086 (CEVA)
- BNO08x_ceva.pdf: BNO08X Datasheet 1000-3927 v1.17 (2023), https://www.ceva-ip.com/wp-content/uploads/BNO080_085-Datasheet.pdf (covers both). BNO086-Datasheet.pdf URL returned HTML.
- No gyro/accel noise or offset in CEVA doc (raw sensors in BMF055 datasheet, not fetched). SH-2: accel +/-8 g, gyro +/-2000 dps.

## TDK InvenSense (all MIRRORS)
- MPU-6000-6050_rev3.4_mirror-penn.pdf: actually Rev 3.2, 11/16/2011 (file name misleading; rev 3.4 08/19/2013 exists, not obtained). https://alliance.seas.upenn.edu/~medesign/wiki/uploads/Guides/MPU6050_datasheet.pdf
- MPU-9250_rev1.1_mirror-xdevs.pdf: PS-MPU-9250A-01 Rev 1.1, 06/20/2016. https://xdevs.com/doc/TDK/MPU-9250_Rev_1.1.pdf
- ICM-20948_v1.3_mirror-sparkfun.pdf: DS-000189 Rev 1.3, 06/02/2017. https://cdn.sparkfun.com/assets/7/f/e/c/d/DS-000189-ICM-20948-v1.3.pdf
- ICM-42688-P_rev1.2_mirror-chipdip.pdf: DS-000347 Rev 1.2, 04/19/2020, pre-production. https://static.chipdip.ru/lib/617/DOC014617647.pdf. TDK official v1.6 (product.tdk.com) 403; TDK page lists v1.8 (2023-07-27) - not read.

## Discrepancies / doubts
- ICM-42688-P and MPU-6050 values are from older revisions than the newest.
- MPU-6050 accel noise printed "g/sqrtHz" in text extraction (mu lost); 400 ug/sqrtHz is the known unit of the column.
- Group delay: only ICM-42688-P tabulates it; others in register maps (not read).

## from part: imu2

### imu2 sources
All files in /data/tenth/datasheets/
- Xsens MTi-1/2/3: MTi-1-series_rev2019A.pdf (xsens.com, Doc MT0512P Rev 2019.A Dec 2019). Product page https://www.xsens.com/products/sensor-modules/xsens-mti-1-series via WebFetch (no revision, (c)2026). CONFLICT: gyro 10 deg/h/0.007 and accel 120 ug (2019) vs 6 deg/h/0.003 and 70 ug (2026 page); orientation output up to 100 Hz (datasheet) vs "up to 1 kHz" (page). mtidocs.xsens.com/sensor-specifications 404. Newer datasheet (2508050 at mouser) was HTML-blocked.
- VectorNav VN-100: VN-100_product-brief.pdf (vectornav.com, 12-0024-R3, 2024). Cross-check Metromatics page (brochure 12-0022-R6) via WebFetch: identical. Full datasheet/UM001 not read. Unverified: offsets.
- MicroStrain 3DM-CV7: 3DM-CV7-AR_mirror-metromatics.pdf (mirror, "3DM-CV7 Series Product Data Sheet", revision not printed). microstrain.com originals HTML/522. Datasheet variant table lists GV7 names (copy error). HBK page 403. GX5-25 not collected.
- WitMotion WT901C-TTL: WT901_amazon-hosted.pdf (v23-0627, seller-hosted copy, mirror). RS232 v23-0104 / RS485 v23-0113 on robotshop CDN were HTML-blocked. WT901B not collected. Mag range inconsistent inside the doc (+-4900 uT vs +-2 Gauss). No noise density / bias instability published.
- Intel D435i: RealSense-D400_Mar-2026.pdf (realsenseai.com, Rev 023, 337029-017, Tables 4-25/4-26), Intel-PCN118035-00.pdf (14 Jan 2021). Intel gives no noise/offsets. D435i may carry BMI055 (K38179-100) or BMI085 (K38179-110).
- BMI055: BMI055_BST-BMI055-DS000_mirror-chipsmall.pdf (BST-BMI055-DS000-08 Rev 1.2 July 2014, preliminary; mirror). BMI085 chip datasheet not collected.

## from part: lidar3d

### lidar3d sources
Local files in /data/tenth/datasheets/: Livox-Mid-360_UserManual_CHS_v1.2_mirror-amovlab.pdf (v1.2 2024.04), Livox-Mid-Series_UserManual_EN_v1.2_20190809.pdf (Mid-40/100), Unitree-L1_UserManual_v1.1.pdf (2024.06), Unitree-L2_UserManual_EN.pdf (v1.1 2024.10), RoboSense-AiryLite_UserGuide_mirror-generationrobots.pdf (v1.0 2026/1/14), Ouster-OS0_datasheet_rev7p1_v3p2.pdf, Ouster-OS1_datasheet_rev7_v3p0.pdf (+ _mirror-shopify), Velodyne-VLP-16 / PuckLITE / PuckHiRes mirror-shopify.
Read via WebFetch only (no PDF): livoxtech.com specs pages (mid-360, avia, mid-40-and-mid-100, mid-70, hap), robosense.ai Airy/E1R/Helios pages, hesaitech.com JT16 (?p=6020, /product/jt16/) and XT32 pages. Avia/Mid-70 manual text via wiki.aifitlab.com copies (secondary, no version/date).
Discrepancies: Mid-360 min detect 0.1 m; Mid-40 manual says Mid series <1 m undetected, Mid-70 copy says 0.05 m. Mid-40 coverage: manual (0.1 s ~32-line, 0.5 s ~64-line, 1.4 s ~100 %) vs product page numbers 20/68/93 % at 0.1/0.5/1 s (model not named on page). Hesai XT family weight <600 g (one page) vs 800 g (XT16/XT32 spec table). Hesai JT128 FOV 189 vs 187 deg (press). Airy weight <240 g vs wiki 230+-20. E1R page size '7x35x75 mm' implausible.
Not obtained: Hesai JT16/XT16 manuals (HTTP 405/HTML block), Pandar QT64 page 404, Helios 16 spec table (RoboSense page gave no table; 1000 g only from search snippet), Airy/E1R datasheet PDFs, Ouster OS1/OS0 official-site pages.

