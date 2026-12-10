"""Receive EMG batches from the ESP32 over Wi-Fi.

Each line is E,<t0_us>,mv,mv,... The time is the ESP32 clock at the first
sample. The other samples in that batch are 1000 us apart. A jump larger
than one batch is stored as the later timestamp, not filled in.
"""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path

PORT = 8765
PERIOD_US = 1000
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "wifi_emg.csv"
STATUS = ROOT / "data" / "wifi_emg_status.json"


def parse_batch(line):
    if not line.startswith("E,"):
        return None
    parts = line.split(",")
    if len(parts) < 3:
        return None
    try:
        stamp = int(parts[1])
        values = [int(part) for part in parts[2:]]
    except ValueError:
        return None
    if stamp < 0 or not values:
        return None
    for value in values:
        if value < 0 or value > 3300:
            return None
    return stamp, values


def serve(host="0.0.0.0", port=PORT, out_path=OUT, status_path=STATUS):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists():
        out_path.write_text("t_us,mv\n", encoding="utf-8")
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, port))
    listener.listen(1)
    listener.settimeout(2.0)
    print(f"wifi emg listening on {port}", flush=True)
    rows = 0
    gaps = 0
    last_end = None
    client_name = ""
    while True:
        try:
            client, address = listener.accept()
        except socket.timeout:
            continue
        client_name = f"{address[0]}:{address[1]}"
        print(f"esp connected {client_name}", flush=True)
        client.settimeout(5.0)
        buffer = bytearray()
        try:
            while True:
                try:
                    data = client.recv(4096)
                except socket.timeout:
                    continue
                if not data:
                    break
                buffer.extend(data)
                while b"\n" in buffer:
                    raw, _, buffer = buffer.partition(b"\n")
                    parsed = parse_batch(raw.decode("ascii", "ignore").strip())
                    if parsed is None:
                        continue
                    stamp, values = parsed
                    if last_end is not None and stamp > last_end + 2 * PERIOD_US:
                        gaps += 1
                    with out_path.open("a", encoding="utf-8") as handle:
                        for index, value in enumerate(values):
                            handle.write(f"{stamp + index * PERIOD_US},{value}\n")
                    rows += len(values)
                    last_end = stamp + PERIOD_US * len(values)
                    if rows % 1000 < len(values):
                        status_path.write_text(
                            json.dumps(
                                {
                                    "client": client_name,
                                    "rows": rows,
                                    "gaps": gaps,
                                    "last_t_us": last_end,
                                }
                            ),
                            encoding="utf-8",
                        )
                        print(f"rows {rows} gaps {gaps}", flush=True)
        finally:
            client.close()
            print(f"esp disconnected {client_name}", flush=True)


def main():
    while True:
        try:
            serve()
        except OSError as exc:
            print(f"wifi emg waiting: {exc}", flush=True)
            time.sleep(2)


if __name__ == "__main__":
    main()
