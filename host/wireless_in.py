"""Keep one PPG series from the same samples arriving on Wi-Fi and Bluetooth.

The ESP32 stamps every sample and gives it one sequence number. Whichever
radio delivers that number first is kept. The other copy is discarded. A
sequence neither radio delivers stays missing.
"""

import socket
import struct
import threading
import time

ABSENT = 0xFFFFFFFF
HOLD_S = 0.40


def parse_wifi_line(line):
    parts = line.strip().split(",")
    if len(parts) not in (4, 6) or parts[0] != "P":
        return None
    sample = {
        "seq": int(parts[1]),
        "t_us": int(parts[2]),
        "green": int(parts[3]),
        "optical": len(parts) == 6,
    }
    if sample["optical"]:
        sample["word0"] = int(parts[4])
        sample["word1"] = int(parts[5])
    else:
        sample["word0"] = None
        sample["word1"] = None
    return sample


def parse_ack(line):
    parts = line.strip().split(",")
    if len(parts) != 4 or parts[0] != "A" or parts[2] != "ok":
        return None
    return {"id": int(parts[1]), "seq": int(parts[3])}


def parse_ble_packet(data):
    if len(data) != 20:
        return None
    seq, t_lo, t_hi, green, word0, word1 = struct.unpack("<IIHHII", data)
    optical = not (word0 == ABSENT and word1 == ABSENT)
    return {
        "seq": seq,
        "t_us": (t_hi << 32) | t_lo,
        "green": green,
        "optical": optical,
        "word0": word0 if optical else None,
        "word1": word1 if optical else None,
    }


class Merger:
    def __init__(self, hold_s=HOLD_S):
        self.hold_s = hold_s
        self.pending = {}
        self.expected = None
        self.kept = []
        self.wifi_n = 0
        self.ble_n = 0
        self.duplicate = 0
        self.gaps = 0
        self.kept_wifi = 0
        self.kept_ble = 0
        self._last = None
        self._lock = threading.Lock()

    def offer(self, sample, source, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            if source == "wifi":
                self.wifi_n += 1
            elif source == "ble":
                self.ble_n += 1
            else:
                raise ValueError(source)
            seq = sample["seq"]
            if seq in self.pending or (self.expected is not None and seq < self.expected):
                self.duplicate += 1
                self._flush(now)
                return
            if self.expected is None:
                self.expected = seq
            row = dict(sample)
            row["source"] = source
            self.pending[seq] = row
            self._flush(now)

    def _flush(self, now):
        while self.expected in self.pending:
            row = self.pending.pop(self.expected)
            self.kept.append(row)
            if row["source"] == "wifi":
                self.kept_wifi += 1
            else:
                self.kept_ble += 1
            self.expected += 1
            self._last = now
        if not self.pending or self._last is None:
            return
        oldest = min(self.pending)
        if oldest > self.expected and now - self._last >= self.hold_s:
            self.gaps += oldest - self.expected
            self.expected = oldest
            self._flush(now)

    def snapshot(self):
        with self._lock:
            return {
                "wifi": self.wifi_n,
                "ble": self.ble_n,
                "kept": len(self.kept),
                "kept_wifi": self.kept_wifi,
                "kept_ble": self.kept_ble,
                "duplicate": self.duplicate,
                "gaps": self.gaps,
                "expected": self.expected,
            }


class WifiListener(threading.Thread):
    def __init__(self, merger, host="0.0.0.0", port=8765):
        super().__init__(daemon=True)
        self.merger = merger
        self.host = host
        self.port = port
        self._stop = threading.Event()
        self.server = None

    def stop(self):
        self._stop.set()
        if self.server is not None:
            try:
                self.server.close()
            except OSError:
                pass

    def run(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        server.listen(1)
        server.settimeout(0.5)
        self.server = server
        while not self._stop.is_set():
            try:
                conn, _addr = server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.5)
            buf = bytearray()
            while not self._stop.is_set():
                try:
                    data = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not data:
                    break
                buf.extend(data)
                while b"\n" in buf:
                    raw, _, buf = buf.partition(b"\n")
                    sample = parse_wifi_line(raw.decode("ascii", "replace"))
                    if sample is not None:
                        self.merger.offer(sample, "wifi")
            try:
                conn.close()
            except OSError:
                pass
        try:
            server.close()
        except OSError:
            pass


TX_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"


class BleListener(threading.Thread):
    def __init__(self, merger):
        super().__init__(daemon=True)
        self.merger = merger
        self.ready = threading.Event()
        self.error = ""

    def run(self):
        try:
            import asyncio
            from bleak import BleakClient, BleakScanner
        except Exception as exc:
            self.error = type(exc).__name__ + " " + str(exc)
            return

        async def loop():
            device = await BleakScanner.find_device_by_name("bio-ppg", timeout=20.0)
            if device is None:
                self.error = "bio-ppg not advertising"
                return
            async with BleakClient(device) as client:
                def on_notify(_sender, data):
                    sample = parse_ble_packet(bytes(data))
                    if sample is not None:
                        self.merger.offer(sample, "ble")

                await client.start_notify(TX_UUID, on_notify)
                self.ready.set()
                while True:
                    await asyncio.sleep(0.5)

        try:
            asyncio.run(loop())
        except Exception as exc:
            self.error = type(exc).__name__ + " " + str(exc)


def prove(seconds_down=5):
    merger = Merger()
    wifi = WifiListener(merger)
    ble = BleListener(merger)
    wifi.start()
    ble.start()
    deadline = time.time() + 35
    while time.time() < deadline:
        snap = merger.snapshot()
        print("WARM", snap, ble.error, flush=True)
        if snap["wifi"] >= 25 and snap["ble"] >= 25:
            break
        time.sleep(1)
    both = merger.snapshot()
    print("BOTH", both, "BLE_ERR", ble.error, flush=True)
    wifi.stop()
    time.sleep(seconds_down)
    down = merger.snapshot()
    print("WIFI_DOWN", down, flush=True)
    print(
        "DURING_GAP",
        "ble_arrivals", down["ble"] - both["ble"],
        "kept", down["kept"] - both["kept"],
        "kept_ble", down["kept_ble"] - both["kept_ble"],
        flush=True,
    )
    again = WifiListener(merger)
    again.start()
    time.sleep(6)
    back = merger.snapshot()
    print("WIFI_BACK", back, flush=True)
    again.stop()
    ble_alive = down["ble"] > both["ble"] and down["kept"] > both["kept"]
    both_alive = both["wifi"] >= 25 and both["ble"] >= 25
    print("LINKS", "BOTH_SOLID" if both_alive else "BOTH_NOT_READY",
          "BLE_CARRIED_GAP" if ble_alive else "BLE_GAP_FAILED", flush=True)


if __name__ == "__main__":
    prove()
