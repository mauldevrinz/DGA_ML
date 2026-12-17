#!/usr/bin/env python3
"""Lightweight live TUI dashboard for Kria KV260 local HDMI console (/dev/tty1)."""

import os
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import datetime

DB_PATH = "sensor_stream.db"
LOG_PATH = "logs/serial_ws.log"
FPGA_NODE = "/sys/firmware/devicetree/base/axi/fault_snn_top@A0000000"

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
BLUE = "\033[34m"

running = True


def handle_signal(_signum, _frame):
    global running
    running = False


signal.signal(signal.SIGINT, handle_signal)
signal.signal(signal.SIGTERM, handle_signal)


def is_proc_running(pattern: str) -> bool:
    try:
        res = subprocess.run(
            ["pgrep", "-f", pattern],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=1,
        )
        return res.returncode == 0
    except Exception:
        return False


def get_mem_info():
    total_kb = avail_kb = 0
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
    except Exception:
        pass
    if total_kb == 0:
        return 0.0, 0.0, 0.0
    used_kb = total_kb - avail_kb
    pct = (used_kb / total_kb) * 100.0
    return used_kb / 1024.0, total_kb / 1024.0, pct


def get_load_avg() -> str:
    try:
        with open("/proc/loadavg", "r") as f:
            parts = f.read().split()
            return f"{parts[0]} {parts[1]} {parts[2]}"
    except Exception:
        return "N/A"


def bar(pct: float, width: int = 18) -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int((pct / 100.0) * width)
    color = GREEN if pct < 60 else (YELLOW if pct < 85 else RED)
    return f"{color}[{'#' * filled}{'-' * (width - filled)}]{RESET} {pct:5.1f}%"


def get_latest_sensor():
    if not os.path.exists(DB_PATH):
        return None
    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=0.5)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 1"
        ).fetchone()
        conn.close()
        return dict(row) if row else None
    except Exception:
        return None


def get_recent_logs(n: int = 5):
    if not os.path.exists(LOG_PATH):
        return ["(log belum tersedia)"]
    try:
        with open(LOG_PATH, "r", errors="replace") as f:
            lines = f.read().splitlines()
        return lines[-n:] if lines else ["(log kosong)"]
    except Exception as e:
        return [f"(gagal baca log: {e})"]


def fmt(val, suffix="", prec=2):
    if val is None:
        return "N/A"
    try:
        return f"{float(val):.{prec}f}{suffix}"
    except Exception:
        return str(val)


def cell(label: str, val, prec: int = 2, suffix: str = "", width: int = 18) -> str:
    text = f"{label:<8}: {fmt(val, suffix, prec)}"
    return f"{text:<{width}}"


def render():
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fpga_ok = os.path.exists(FPGA_NODE)
    ws_ok = is_proc_running("[s]erial_ws.py")
    influx_ok = is_proc_running("[i]nfluxd")
    used_mb, total_mb, mem_pct = get_mem_info()
    load_str = get_load_avg()
    s = get_latest_sensor()
    logs = get_recent_logs(5)

    sep = f"{DIM}{'-' * 76}{RESET}"
    out = ["\033[H\033[2J"]
    out.append(f"{BOLD}{CYAN}{'=' * 76}{RESET}")
    out.append(f"{BOLD}{CYAN}  DGA_ML // KRIA KV260 LIVE MONITOR{RESET}              {DIM}{now}{RESET}")
    out.append(f"{BOLD}{CYAN}{'=' * 76}{RESET}")

    fpga_s = f"{GREEN}ACTIVE{RESET}" if fpga_ok else f"{RED}INACTIVE{RESET}"
    ws_s = f"{GREEN}RUNNING{RESET}" if ws_ok else f"{RED}STOPPED{RESET}"
    inf_s = f"{GREEN}OK{RESET}" if influx_ok else f"{YELLOW}DOWN{RESET}"

    out.append(f"  FPGA PL  : {fpga_s:<18} WebSocket : {ws_s:<18} InfluxDB : {inf_s}")
    out.append(f"  CPU Load : {BOLD}{load_str:<16}{RESET} RAM : {bar(mem_pct)} ({used_mb:.0f}/{total_mb:.0f} MB)")

    if s:
        out.append(sep)
        out.append(f"{BOLD}{BLUE}  [ POWER RAILS ]{RESET}")
        out.append(
            f"  Kria       : {fmt(s.get('kria_v'), 'V'):<8} {fmt(s.get('kria_i'), 'A'):<8} {BOLD}{fmt(s.get('kria_p'), 'W')}{RESET}"
        )
        out.append(
            f"  Actuator   : {fmt(s.get('ina_actuator_v'), 'V'):<8} {fmt(s.get('ina_actuator_i'), 'A'):<8} {fmt(s.get('ina_actuator_p'), 'W')}"
        )
        out.append(
            f"  Sensor MCU : {fmt(s.get('ina_sensor_mcu_v'), 'V'):<8} {fmt(s.get('ina_sensor_mcu_i'), 'A'):<8} {fmt(s.get('ina_sensor_mcu_p'), 'W')}"
        )

        out.append(sep)
        out.append(f"{BOLD}{BLUE}  [ CHAMBER, SAMPLE & FLOW ]{RESET}  {DIM}ID #{s.get('id', '?')} | {s.get('ts_iso', 'N/A')}{RESET}")
        out.append(
            f"  Chamber : {fmt(s.get('temp_chamber'), ' C'):<9} {fmt(s.get('hum_chamber'), '%'):<8} "
            f"Setpoint: {fmt(s.get('setpoint_c'), ' C'):<8} Peltier: {s.get('peltier_mode', 'N/A')}"
        )
        out.append(
            f"  Sample  : {fmt(s.get('temp_sample'), ' C'):<9} {fmt(s.get('hum_sample'), '%'):<8} "
            f"Flow In : {fmt(s.get('flow_inlet'), ' L/m')}"
        )

        out.append(sep)
        out.append(f"{BOLD}{BLUE}  [ GAS SENSORS (TGS & MQ) ]{RESET}")
        out.append(
            "  " + cell("TGS2600", s.get("tgs2600")) + cell("TGS2611", s.get("tgs2611"))
            + cell("TGS2610", s.get("tgs2610")) + cell("TGS822", s.get("tgs822"))
        )
        out.append(
            "  " + cell("TGS813", s.get("tgs813")) + cell("MQ2", s.get("mq2"))
            + cell("MQ3", s.get("mq3")) + cell("MQ4", s.get("mq4"))
        )
        out.append(
            "  " + cell("MQ5", s.get("mq5")) + cell("MQ6", s.get("mq6"))
            + cell("MQ7", s.get("mq7")) + cell("MQ8", s.get("mq8"))
        )
        out.append(
            "  " + cell("MQ9", s.get("mq9")) + cell("MQ135", s.get("mq135"))
        )

        out.append(sep)
        out.append(f"{BOLD}{BLUE}  [ NDIR & IR12EM ]{RESET}")
        out.append(
            "  " + cell("IR_ACT", s.get("ir12em_act")) + cell("IR_REF", s.get("ir12em_ref"))
            + cell("RATIO", s.get("ndir_ratio"), prec=4) + cell("BASELN", s.get("ndir_baseline"), prec=4)
        )
        out.append(
            "  " + cell("RESP", s.get("ndir_response"), prec=4) + cell("ABSORB", s.get("ndir_absorbance"), prec=4)
            + f"VALID   : {str(s.get('ndir_valid')):<8} " + f"READY : {s.get('ndir_baseline_ready')}"
        )
    else:
        out.append(sep)
        out.append(f"  {YELLOW}[ SENSOR ] Menunggu data dari {DB_PATH}...{RESET}")

    out.append(sep)
    out.append(f"{BOLD}{BLUE}  [ RECENT BACKEND LOGS (serial_ws.py) ]{RESET}")
    for line in logs:
        out.append(f"  {DIM}{line[:72]}{RESET}")

    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()


def main():
    while running:
        render()
        for _ in range(15):
            if not running:
                break
            time.sleep(0.1)


if __name__ == "__main__":
    main()
