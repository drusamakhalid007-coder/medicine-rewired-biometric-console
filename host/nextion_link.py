"""Nextion UART link for choosing a Wi-Fi network on the device.

The panel is the display. This module does not draw the pages. Three button
events in Nextion Editor send one line each (the trailing printh is a newline):

    prints "wifi.scan",0
    printh 0A
    prints "wifi.next",0
    printh 0A
    prints "wifi.join",0
    printh 0A

Join reads the password already typed into the text field tPass. The current
network is written to tSsid, and a short status to tStatus. A password is
never written back to the panel or into a status string.

The first page is named start and has one touch button:

    prints "session.start",0
    printh 0A

The Pi shows that page at boot. The sensors may already be powered. Pressing
Start is what opens a recording, then the panel changes to the page named run.
"""

from __future__ import annotations

END = b"\xff\xff\xff"


def encode(command):
    return command.encode("ascii") + END


def panel_text(value, limit=40):
    cleaned = []
    for character in str(value):
        if character == '"' or character == "\\":
            continue
        if 32 <= ord(character) < 127:
            cleaned.append(character)
    return "".join(cleaned)[:limit]


def take_frames(buffer):
    """Pull complete Nextion frames and newline commands out of a byte buffer."""
    frames = []
    while True:
        mark = buffer.find(END)
        newline = buffer.find(b"\n")
        if mark == -1 and newline == -1:
            break
        if mark != -1 and (newline == -1 or mark < newline):
            frame = bytes(buffer[:mark])
            del buffer[: mark + len(END)]
            if frame:
                frames.append(frame)
            continue
        line = bytes(buffer[:newline]).strip(b"\r")
        del buffer[: newline + 1]
        if line:
            frames.append(line)
    return frames


def parse_frame(frame):
    if not frame:
        return {"kind": "empty"}
    if frame[0] == 0x70:
        text = frame[1:].split(b"\x00", 1)[0].decode("utf-8", "replace")
        return {"kind": "text", "text": text}
    if frame[0] == 0x71 and len(frame) >= 5:
        return {"kind": "number", "value": int.from_bytes(frame[1:5], "little", signed=True)}
    if frame[0] == 0x65 and len(frame) >= 3:
        event = frame[3] if len(frame) > 3 else 0
        return {"kind": "touch", "page": frame[1], "component": frame[2], "event": event}
    try:
        text = frame.decode("ascii")
    except UnicodeDecodeError:
        return {"kind": "binary"}
    if all(32 <= byte < 127 for byte in frame):
        return {"kind": "line", "text": text.strip()}
    return {"kind": "binary"}


def start_page():
    """Boot screen. The Start button is already drawn on page start."""
    return [encode("page start"), encode('tStatus.txt="Press Start"')]


def begin_session(frame):
    """Commands for a Start press. None when the frame is some other event."""
    event = parse_frame(frame)
    if event.get("kind") != "line" or event.get("text") != "session.start":
        return None
    return [encode("page run"), encode('tStatus.txt="Sensors started"')]


class WifiPanel:
    """Scan, step through, and join networks. The scan and join actions are injected."""

    def __init__(self, scan, connect, status_attr="tStatus.txt", ssid_attr="tSsid.txt", pass_attr="tPass.txt"):
        self.scan = scan
        self.connect = connect
        self.status_attr = status_attr
        self.ssid_attr = ssid_attr
        self.pass_attr = pass_attr
        self.networks = []
        self.index = 0
        self.awaiting_password = False
        self.status = "Ready"

    def handle(self, frame):
        event = parse_frame(frame)
        if self.awaiting_password:
            self.awaiting_password = False
            if event.get("kind") == "text":
                return self._join(event.get("text") or "")
            self.status = "Password field missing"
            return self._show()
        if event.get("kind") != "line":
            return []
        command = event["text"]
        if command == "wifi.scan":
            return self._scan()
        if command == "wifi.next":
            return self._next()
        if command == "wifi.join":
            if not self.networks:
                self.status = "Scan first"
                return self._show()
            self.awaiting_password = True
            return [encode(f"get {self.pass_attr}")]
        return []

    def _scan(self):
        found = []
        for name in self.scan() or []:
            name = str(name).strip()
            if name and name not in found:
                found.append(name)
        self.networks = found
        self.index = 0
        self.status = f"{len(found)} networks" if found else "No networks"
        return self._show()

    def _next(self):
        if not self.networks:
            return self._scan()
        self.index = (self.index + 1) % len(self.networks)
        self.status = f"{self.index + 1}/{len(self.networks)}"
        return self._show()

    def _join(self, password):
        ssid = self.networks[self.index]
        message = self.connect(ssid, password)
        self.status = message or "Joined"
        return self._show()

    def current_commands(self):
        return self._show()

    def _show(self):
        ssid = self.networks[self.index] if self.networks else ""
        return [
            encode(f'{self.ssid_attr}="{panel_text(ssid)}"'),
            encode(f'{self.status_attr}="{panel_text(self.status)}"'),
        ]
