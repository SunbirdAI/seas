#!/usr/bin/python3
"""SEAS health reporter: one small JSON status message to a monitoring dashboard.

Runs every 10 minutes from seas-health.timer (as root, so it can read the journal and the modem).
It does not change what goes to the Sunbird API; it copies the latest values the services already
logged, adds Pi, power and network health, and POSTs them to SEAS_DASH_URL with header x-api-key.

Settings (/etc/seas/dashboard.env, created by install.sh --dashboard-url ... --dashboard-key ...):
  SEAS_DASH_URL   e.g. https://example.org/aqingest/telemetry.php
  SEAS_DASH_KEY   the dashboard's upload key (never stored in this repository)
SEAS_DEVICE_ID comes from /etc/seas/seas.env.

The SIM data balance is asked for (USSD *131#) at most every 6 hours and cached, because each
USSD request costs a little airtime on some networks and takes several seconds.
"""
import fcntl
import json
import os
import re
import shutil
import subprocess
import time

import requests

DEVICE_ID = os.environ.get("SEAS_DEVICE_ID", "SEAS-UNSET")
DASH_URL = os.environ.get("SEAS_DASH_URL", "")
DASH_KEY = os.environ.get("SEAS_DASH_KEY", "")
WINDOW_MIN = int(os.environ.get("SEAS_HEALTH_WINDOW_MIN", "10"))   # matches the timer interval

MODEM_PORT = os.environ.get("SEAS_MODEM_PORT", "/dev/ttyUSB2")
MODEM_LOCK = "/tmp/seas-modem.lock"
BALANCE_CODE = os.environ.get("SEAS_BALANCE_USSD", "*131#")
BALANCE_EVERY_S = 6 * 3600
CACHE = "/var/lib/seas/health_cache.json"
FW = "seas-health 1"


def sh(cmd, timeout=10):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def load_cache():
    try:
        with open(CACHE) as f:
            return json.load(f)
    except Exception:
        return {}


def save_cache(c):
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "w") as f:
        json.dump(c, f)


# ---------------------------------------------------------------- Pi health
def pi_health():
    d = {}
    try:
        d["uptime_s"] = int(float(open("/proc/uptime").read().split()[0]))
    except Exception:
        pass
    try:
        d["cpu_temp"] = round(int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000, 1)
    except Exception:
        pass
    m = re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())
    if m:
        d["ram_avail_mb"] = int(m.group(1)) // 1024
    du = shutil.disk_usage("/")
    d["disk_pct"] = round(100 * du.used / du.total)
    thr = sh("vcgencmd get_throttled").strip()
    if thr.startswith("throttled="):
        d["throttled"] = thr.split("=", 1)[1]
    return d


def ups_voltage():
    """Bus voltage from an INA219 at 0x40-0x45 (0x42 on the Waveshare UPS HAT)."""
    try:
        import smbus
        bus = smbus.SMBus(1)
        for a in (0x42, 0x40, 0x41, 0x43, 0x44, 0x45):
            try:
                raw = bus.read_i2c_block_data(a, 0x02, 2)
                v = ((raw[0] << 8 | raw[1]) >> 3) * 0.004
                if 0.5 < v < 30:
                    return round(v, 3)
            except OSError:
                continue
    except Exception:
        pass
    return None


# ---------------------------------------------------------------- network
def network():
    d = {}
    route = sh("ip route get 1.1.1.1")
    m = re.search(r"dev (\S+)", route)
    d["net_link"] = m.group(1) if m else None
    w = sh("iw dev wlan0 link")
    m = re.search(r"signal: (-?\d+) dBm", w)
    d["wifi_dbm"] = int(m.group(1)) if m else None
    m = re.search(r"SSID: (.+)", w)
    d["wifi_ssid"] = m.group(1).strip() if m else None
    for k, f in (("gsm_rx_mb", "rx_bytes"), ("gsm_tx_mb", "tx_bytes")):
        try:
            d[k] = round(int(open(f"/sys/class/net/usb0/statistics/{f}").read()) / 1048576, 2)
        except Exception:
            pass
    return d


def modem(cache):
    """Signal, operator, mode, ICCID and (every 6 h) the data balance, over the AT port."""
    d = {}
    if not os.path.exists(MODEM_PORT):
        return d
    try:
        import serial
    except ImportError:
        return d
    with open(MODEM_LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return d
        try:
            s = serial.Serial(MODEM_PORT, 115200, timeout=1)
        except Exception:
            return d

        def at(c, wait=1.5):
            s.reset_input_buffer()
            s.write((c + "\r").encode())
            time.sleep(wait)
            return s.read(4000).decode(errors="replace")

        at("ATE0", 0.5)
        m = re.search(r"\+CSQ: (\d+),", at("AT+CSQ"))
        if m and m.group(1) != "99":
            csq = int(m.group(1))
            d["gsm_csq"], d["gsm_rssi_dbm"] = csq, -113 + 2 * csq
        m = re.search(r'\+COPS: \d,\d,"([^"]+)"', at("AT+COPS?"))
        if m:
            d["gsm_operator"] = m.group(1)[:20]
        cpsi = at("AT+CPSI?")
        m = re.search(r"\+CPSI: ([A-Z0-9 ]+),", cpsi)
        if m:
            d["gsm_mode"] = m.group(1).strip()[:12]
        m = re.search(r"EUTRAN-BAND\d+", cpsi)
        if m:
            d["gsm_band"] = m.group(0)
        if d.get("gsm_mode") == "LTE":   # +CPSI LTE: ...,RSRQ,RSRP,RSSI,RSSNR
            parts = cpsi.split(",")
            try:
                d["gsm_rsrp_dbm"] = int(parts[11]) / 10
            except Exception:
                pass
        m = re.search(r"\+ICCID: (\d+)", at("AT+CICCID"))
        if m:
            d["sim_iccid"] = m.group(1)

        if time.time() - cache.get("bal_t", 0) > BALANCE_EVERY_S:
            at('AT+CSCS="GSM"', 0.5)
            r = at(f'AT+CUSD=1,"{BALANCE_CODE}",15', 12)
            m = re.search(r'\+CUSD: \d,"([^"]*)"', r, re.S)
            if m:
                txt = decode_ussd(m.group(1))
                cache["bal_text"], cache["bal_t"] = txt[:200], time.time()
                cache["bal_at"] = time.strftime("%Y-%m-%d %H:%M", time.localtime())
                mb = parse_mb(txt)
                if mb is not None:
                    cache["data_mb"] = mb
        s.close()
    if "bal_at" in cache:
        d["gsm_balance_at"] = cache["bal_at"]
        d["gsm_balance_text"] = cache.get("bal_text")
        d["gsm_data_mb"] = cache.get("data_mb")
    return d


def decode_ussd(raw):
    """USSD replies come as plain text or, on some networks (e.g. Airtel UG), as UCS-2 hex."""
    raw = raw.strip()
    if len(raw) >= 8 and len(raw) % 4 == 0 and re.fullmatch(r"[0-9A-Fa-f]+", raw):
        try:
            raw = bytes.fromhex(raw).decode("utf-16-be")
        except ValueError:
            pass
    return " ".join(raw.split())


def parse_mb(txt):
    """Largest data amount in a balance reply, in MB ('1.42 GB', '350MB', '0 MB')."""
    best = None
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(GB|MB|KB)", txt, re.I):
        mb = float(num) * {"GB": 1024, "MB": 1, "KB": 1 / 1024}[unit.upper()]
        best = mb if best is None else max(best, mb)
    return round(best, 1) if best is not None else None


# ---------------------------------------------------------------- what the services did
def services():
    d = {}
    env = sh(f'journalctl -u seas-env-logger --since "-{WINDOW_MIN}min" -o cat --no-pager', 15)
    d["env_ok"] = env.count("Data uploaded successfully")
    d["env_fail"] = env.count("Upload failed")
    pay = [l for l in env.splitlines() if "Payload: " in l]
    if pay:
        try:
            p = json.loads(pay[-1].split("Payload: ", 1)[1])
            for k_out, k_in in (("db", "db_level"), ("temp", "temperature"), ("hum", "humidity"),
                                ("pres", "pressure"), ("aq", "air_quality")):
                d[k_out] = p.get(k_in)
        except Exception:
            pass
    inf = sh(f'journalctl -u seas-noise-inference --since "-{WINDOW_MIN}min" -o cat --no-pager', 15)
    d["inf_ok"] = inf.count("Inference data uploaded")
    d["inf_fail"] = inf.count("ERROR uploading inference")
    d["mic_fault"] = inf.count("MIC FAULT")
    sent = re.findall(r"\[DEBUG\] Sent (.+?) \((\d\.\d+)\); upload code", inf)
    if sent:
        d["label"], d["label_p"] = sent[-1][0][:80], float(sent[-1][1])
    labels = [x[0].split(" (")[0] for x in sent]
    if labels:
        d["categories"] = {c: labels.count(c) for c in sorted(set(labels))}
    d["svc_env"] = sh("systemctl is-active seas-env-logger").strip()
    d["svc_inf"] = sh("systemctl is-active seas-noise-inference").strip()
    return d


def main():
    if not DASH_URL or not DASH_KEY:
        print("SEAS_DASH_URL / SEAS_DASH_KEY not set; nothing to do")
        return
    cache = load_cache()
    rec = {"device_id": DEVICE_ID, "kind": "seas", "fw": FW, "window_min": WINDOW_MIN}
    rec.update(pi_health())
    rec["ups_v"] = ups_voltage()
    rec.update(network())
    rec.update(modem(cache))
    rec.update(services())
    save_cache(cache)
    body = json.dumps({k: v for k, v in rec.items() if v is not None}, separators=(",", ":"))
    try:
        r = requests.post(DASH_URL, data=body, timeout=20,
                          headers={"x-api-key": DASH_KEY, "Content-Type": "application/json"})
        print(f"sent {len(body)} bytes: {r.status_code}")
    except Exception as e:
        print("send failed:", e)


if __name__ == "__main__":
    main()
