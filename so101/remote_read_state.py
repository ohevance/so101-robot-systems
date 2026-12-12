"""Read-only look at an SO-101 setup on a Jetson: system, docker, calibration files, cameras, serial ports, servo bus.

The servo bus part sends PING, READ and SYNC READ instructions only. It never sends a write of any kind,
so no register changes and no motor moves. The script itself writes no file on the machine it runs on.
The result is one JSON document on standard output.
Runs with the Python standard library alone (python3 of JetPack 6: Python 3.10).

When the user may not open a serial port (not in the dialout group), the bus part runs a second time inside a
container of the LeRobot image that is already on the machine, the way LeRobot itself reaches the ports there.
That container is removed when it ends (docker run --rm). For this the starter hands over the text of this
script in the global name SOURCE_TEXT.
"""

from __future__ import annotations

import fcntl
import glob
import json
import os
import select
import statistics
import struct
import subprocess
import sys
import termios
import time

BROADCAST_ID = 0xFE
INSTRUCTION_PING = 0x01
INSTRUCTION_READ = 0x02
INSTRUCTION_SYNC_READ = 0x82
HEADER = b"\xff\xff"
SMALLEST_LENGTH_FIELD = 2  # error byte + checksum
SCAN_FIRST_ID = 0
SCAN_LAST_ID = 253
SCAN_REPLY_TIMEOUT_SECONDS = 0.020
READ_REPLY_TIMEOUT_SECONDS = 0.050
QUIET_AFTER_REPLY_SECONDS = 0.001
PASSIVE_LISTEN_SECONDS = 0.3
REPETITIONS_OF_NORMAL_READS = int(os.environ.get("SO101_NORMAL_REPETITIONS", "200"))
REPETITIONS_OF_SYNC_READS = int(os.environ.get("SO101_SYNC_REPETITIONS", "200"))
REPETITIONS_OF_EDGE_READS = 5
REPETITIONS_OF_SYNC_READS_WITH_A_SILENT_ID = 20
FOLLOWER_SUPPLY_VOLTS_AT_LEAST = 9.0
EXAMPLES_KEPT_PER_REPLY_KIND = 2
FILES_LISTED_AT_MOST = 40
FOLDER_DEPTH_SEARCHED = 6
HOMING_OFFSET_SIGN_BIT = 0x800
BYTES_READ_AT_MOST_AT_ONCE = 4096
DECIMALS_OF_REPLY_MILLISECONDS = 3
KIBIBYTES_PER_MEBIBYTE = 1024
BYTES_PER_GIBIBYTE = 2**30
SECONDS_PER_MINUTE = 60
PROCESSES_LISTED_AT_MOST = 20
CHARACTERS_OF_A_PROCESS_SHOWN = 160
WORDS_OF_A_COMMAND_SHOWN = 12
DOCKER_LINES_KEPT_AT_MOST = 30
# Video for Linux ioctl numbers and sizes (linux/videodev2.h). These four only list what a camera offers.
VIDIOC_QUERYCAP = 0x80685600
VIDIOC_ENUM_FMT = 0xC0405602
VIDIOC_ENUM_FRAMESIZES = 0xC02C564A
VIDIOC_ENUM_FRAMEINTERVALS = 0xC034564B
SIZE_OF_V4L2_CAPABILITY = 104
V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_FRMSIZE_TYPE_DISCRETE = 1
V4L2_FRMIVAL_TYPE_DISCRETE = 1
ENTRIES_LISTED_AT_MOST = 64
SECONDS_ALLOWED_FOR_THE_CONTAINER = 900
REPOSITORIES_OF_THE_LEROBOT_IMAGE = ("lerobot-jetson", "lerobot-jetson-onnx")
FOLDERS_NOT_SEARCHED = {".git", "node_modules", "site-packages", "__pycache__", ".venv", "venv", "images", "videos"}

# (name, address, size in bytes): the registers that rustypot's STS3215 definition reads by name.
NORMAL_READS = [
    ("present_position", 56, 2),
    ("present_speed", 58, 2),
    ("present_load", 60, 2),
    ("present_voltage", 62, 1),
    ("present_temperature", 63, 1),
    ("status", 65, 1),
    ("moving", 66, 1),
    ("present_current", 69, 2),
    ("block_56_to_70", 56, 15),
]
# (name, address, size): reads that ask for nothing or leave the documented table (its last address is 86).
EDGE_READS = [
    ("zero_bytes_at_56", 56, 0),
    ("last_register_86", 86, 1),
    ("first_address_after_the_table_87", 87, 1),
    ("across_the_end_80_to_99", 80, 20),
    ("far_outside_200", 200, 2),
    ("whole_table_0_to_86", 0, 87),
    ("two_hundred_bytes_from_0", 0, 200),
    ("last_address_255", 255, 1),
]
# (name, address, size): what the state report shows for each motor. Each is read once.
STATE_REGISTERS = [
    ("firmware_major_version", 0, 1),
    ("firmware_minor_version", 1, 1),
    ("model_number", 3, 2),
    ("baud_rate_index", 6, 1),
    ("return_delay_time", 7, 1),
    ("min_angle_limit", 9, 2),
    ("max_angle_limit", 11, 2),
    ("max_torque_limit", 16, 2),
    ("p_coefficient", 21, 1),
    ("d_coefficient", 22, 1),
    ("i_coefficient", 23, 1),
    ("protection_current", 28, 2),
    ("homing_offset_raw", 31, 2),
    ("operating_mode", 33, 1),
    ("torque_enable", 40, 1),
    ("acceleration", 41, 1),
    ("goal_position", 42, 2),
    ("torque_limit", 48, 2),
    ("lock", 55, 1),
    ("present_position", 56, 2),
    ("present_voltage_tenths_of_a_volt", 62, 1),
    ("present_temperature_celsius", 63, 1),
    ("status", 65, 1),
    ("present_current", 69, 2),
]


def progress(text: str) -> None:
    sys.stderr.write(f"PROGRESS {text}\n")
    sys.stderr.flush()


def checksum_of(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def instruction_packet(motor_id: int, instruction: int, parameters: bytes) -> bytes:
    body = bytes([motor_id, len(parameters) + 2, instruction]) + parameters
    return HEADER + body + bytes([checksum_of(body)])


def ping_packet(motor_id: int) -> bytes:
    return instruction_packet(motor_id, INSTRUCTION_PING, b"")


def read_packet(motor_id: int, address: int, size: int) -> bytes:
    return instruction_packet(motor_id, INSTRUCTION_READ, bytes([address, size]))


def sync_read_packet(motor_ids: list[int], address: int, size: int) -> bytes:
    return instruction_packet(BROADCAST_ID, INSTRUCTION_SYNC_READ, bytes([address, size]) + bytes(motor_ids))


def split_status_packets(received: bytes) -> tuple[list[dict], bytes]:
    """Cut a byte stream into status packets. Returns the packets and the bytes that belong to no packet."""
    packets = []
    leftover = bytearray()
    position = 0
    while position < len(received):
        header_at = received.find(HEADER, position)
        if header_at < 0:
            leftover.extend(received[position:])
            break
        leftover.extend(received[position:header_at])
        if header_at + 4 > len(received):
            leftover.extend(received[header_at:])
            break
        length_field = received[header_at + 3]
        if length_field < SMALLEST_LENGTH_FIELD:
            leftover.append(received[header_at])
            position = header_at + 1
            continue
        packet_end = header_at + 4 + length_field
        if packet_end > len(received):
            leftover.extend(received[header_at:])
            break
        body = received[header_at + 2 : packet_end - 1]
        packets.append(
            {
                "id": received[header_at + 2],
                "error": received[header_at + 4],
                "data": received[header_at + 5 : packet_end - 1],
                "checksum_ok": received[packet_end - 1] == checksum_of(body),
            }
        )
        position = packet_end
    return packets, bytes(leftover)


class SerialBus:
    """A serial port opened for exclusive use at 1 Mbps, 8N1, raw. Restores the port settings on close."""

    def __init__(self, device_path: str) -> None:
        self.device_path = device_path
        self.adapter_echoes = False
        self.file_descriptor = os.open(device_path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(self.file_descriptor, termios.TIOCEXCL)
            self.settings_before = termios.tcgetattr(self.file_descriptor)
            raw_settings = termios.tcgetattr(self.file_descriptor)
            raw_settings[0] = 0  # input flags: no translation
            raw_settings[1] = 0  # output flags: no translation
            raw_settings[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
            raw_settings[3] = 0  # local flags: no echo, no line editing
            raw_settings[4] = termios.B1000000
            raw_settings[5] = termios.B1000000
            raw_settings[6][termios.VMIN] = 0
            raw_settings[6][termios.VTIME] = 0
            termios.tcsetattr(self.file_descriptor, termios.TCSANOW, raw_settings)
            termios.tcflush(self.file_descriptor, termios.TCIOFLUSH)
        except BaseException:
            os.close(self.file_descriptor)
            raise

    def close(self) -> None:
        try:
            termios.tcsetattr(self.file_descriptor, termios.TCSANOW, self.settings_before)
            fcntl.ioctl(self.file_descriptor, termios.TIOCNXCL)
        finally:
            os.close(self.file_descriptor)

    def without_echo(self, received: bytes, sent_packet: bytes) -> bytes:
        """On an adapter that returns what was sent, the reply starts after the copy of the sent packet."""
        if self.adapter_echoes and received.startswith(sent_packet):
            return received[len(sent_packet) :]
        return received

    def read_for(self, seconds: float) -> bytes:
        """Everything that arrives within the given time."""
        received = bytearray()
        deadline = time.monotonic() + seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            readable, _, _ = select.select([self.file_descriptor], [], [], remaining)
            if len(readable) > 0:
                received.extend(os.read(self.file_descriptor, BYTES_READ_AT_MOST_AT_ONCE))
        return bytes(received)

    def send_and_collect(self, packet: bytes, seconds: float) -> bytes:
        """Send one packet and return everything that arrives within the given time."""
        termios.tcflush(self.file_descriptor, termios.TCIFLUSH)
        os.write(self.file_descriptor, packet)
        return self.read_for(seconds)

    def exchange(self, packet: bytes, expected_packets: int, timeout_seconds: float) -> tuple[bytes, float]:
        """Send one packet. Returns the reply (echo removed) and the seconds until its last expected byte."""
        termios.tcflush(self.file_descriptor, termios.TCIFLUSH)
        started = time.monotonic()
        os.write(self.file_descriptor, packet)
        received = bytearray()
        deadline = started + timeout_seconds
        time_of_last_expected_byte = None
        while True:
            now = time.monotonic()
            if time_of_last_expected_byte is not None:
                remaining = time_of_last_expected_byte + QUIET_AFTER_REPLY_SECONDS - now
            else:
                remaining = deadline - now
            if remaining <= 0:
                break
            readable, _, _ = select.select([self.file_descriptor], [], [], remaining)
            if len(readable) == 0:
                continue
            received.extend(os.read(self.file_descriptor, BYTES_READ_AT_MOST_AT_ONCE))
            if time_of_last_expected_byte is None:
                complete_packets = len(split_status_packets(self.without_echo(bytes(received), packet))[0])
                if complete_packets >= expected_packets:
                    time_of_last_expected_byte = time.monotonic()
        finished = time_of_last_expected_byte
        if finished is None:
            finished = time.monotonic()
        return self.without_echo(bytes(received), packet), finished - started


def scan_for_motors(bus: SerialBus) -> list[int]:
    """Ping every id once. Also decides whether the adapter returns a copy of what was sent."""
    raw_reply_of = {}
    for motor_id in range(SCAN_FIRST_ID, SCAN_LAST_ID + 1):
        raw_reply_of[motor_id] = bus.send_and_collect(ping_packet(motor_id), SCAN_REPLY_TIMEOUT_SECONDS)
    replies_that_start_with_the_sent_packet = sum(
        1 for motor_id, raw_reply in raw_reply_of.items() if raw_reply.startswith(ping_packet(motor_id))
    )
    bus.adapter_echoes = replies_that_start_with_the_sent_packet * 2 > len(raw_reply_of)
    found_ids = []
    for motor_id, raw_reply in raw_reply_of.items():
        packets, _ = split_status_packets(bus.without_echo(raw_reply, ping_packet(motor_id)))
        if first_packet_is_a_sound_reply_of(packets, motor_id):
            found_ids.append(motor_id)
    return found_ids


def first_packet_is_a_sound_reply_of(packets: list[dict], motor_id: int) -> bool:
    if len(packets) == 0:
        return False
    first_packet = packets[0]
    checksum_is_right = bool(first_packet["checksum_ok"])
    comes_from_the_motor_asked = first_packet["id"] == motor_id
    return checksum_is_right and comes_from_the_motor_asked


def answers_a_ping(bus: SerialBus, motor_id: int) -> bool:
    reply, _ = bus.exchange(ping_packet(motor_id), 1, READ_REPLY_TIMEOUT_SECONDS)
    packets, _ = split_status_packets(reply)
    return first_packet_is_a_sound_reply_of(packets, motor_id)


def kind_of_reply(reply: bytes, asked_id: int, asked_size: int) -> str:
    """Name what came back for one READ of asked_size bytes from one motor."""
    if len(reply) == 0:
        return "no_answer"
    packets, leftover = split_status_packets(reply)
    if len(packets) == 0:
        return "bytes_that_are_not_a_packet"
    first_packet = packets[0]
    if not first_packet["checksum_ok"]:
        return "wrong_checksum"
    if first_packet["id"] != asked_id:
        return f"answer_from_id_{first_packet['id']}"
    data_size = len(first_packet["data"])
    if data_size == asked_size:
        name = "data_of_the_size_asked"
    elif data_size == 0:
        name = "no_data"
    elif data_size < asked_size:
        name = f"only_{data_size}_bytes"
    else:
        name = f"as_many_as_{data_size}_bytes"
    if len(packets) > 1 or len(leftover) > 0:
        name += "_then_more_bytes"
    return f"{name} err=0x{first_packet['error']:02X}"


def hex_text_of(received: bytes) -> str:
    if len(received) == 0:
        return "(nothing)"
    return received.hex(" ")


def smallest_median_and_largest_of(milliseconds: list[float]) -> tuple[float | None, float | None, float | None]:
    """Smallest, median and largest value, each rounded; three times None when there is no value."""
    if len(milliseconds) == 0:
        return None, None, None
    smallest = round(min(milliseconds), DECIMALS_OF_REPLY_MILLISECONDS)
    median = round(statistics.median(milliseconds), DECIMALS_OF_REPLY_MILLISECONDS)
    largest = round(max(milliseconds), DECIMALS_OF_REPLY_MILLISECONDS)
    return smallest, median, largest


class ReadTally:
    """Counts of what came back for one kind of read, with a few examples and the reply times."""

    def __init__(self) -> None:
        self.requests = 0
        self.kinds: dict[str, int] = {}
        self.examples: dict[str, list[str]] = {}
        self.reply_milliseconds: list[float] = []

    def add(self, sent_packet: bytes, reply: bytes, elapsed_seconds: float, kind: str) -> None:
        self.requests += 1
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        if kind.startswith("data_of_the_size_asked"):
            self.reply_milliseconds.append(elapsed_seconds * 1000.0)
        kept = self.examples.setdefault(kind, [])
        if len(kept) < EXAMPLES_KEPT_PER_REPLY_KIND:
            kept.append(f"sent {sent_packet.hex(' ')} | received {hex_text_of(reply)}")

    def as_dict(self) -> dict:
        smallest, median, largest = smallest_median_and_largest_of(self.reply_milliseconds)
        return {
            "requests": self.requests,
            "kinds": self.kinds,
            "reply_ms_min": smallest,
            "reply_ms_median": median,
            "reply_ms_max": largest,
            "examples": self.examples,
        }


def read_value(bus: SerialBus, motor_id: int, address: int, size: int) -> int | None:
    """One little-endian register value, or None when the reply is not data of the size asked."""
    reply, _ = bus.exchange(read_packet(motor_id, address, size), 1, READ_REPLY_TIMEOUT_SECONDS)
    if not kind_of_reply(reply, motor_id, size).startswith("data_of_the_size_asked err"):
        return None
    return int.from_bytes(split_status_packets(reply)[0][0]["data"], "little")


def state_of_motor(bus: SerialBus, motor_id: int) -> dict:
    state: dict = {"id": motor_id}
    for name, address, size in STATE_REGISTERS:
        state[name] = read_value(bus, motor_id, address, size)
    raw_offset = state["homing_offset_raw"]
    if raw_offset is not None:
        magnitude = raw_offset & (HOMING_OFFSET_SIGN_BIT - 1)
        sign_bit_is_set = (raw_offset & HOMING_OFFSET_SIGN_BIT) != 0
        if sign_bit_is_set:
            state["homing_offset"] = -magnitude
        else:
            state["homing_offset"] = magnitude
    return state


def measure_single_reads(bus: SerialBus, motor_id: int, reads: list[tuple[str, int, int]], repetitions: int) -> dict:
    result = {}
    for name, address, size in reads:
        tally = ReadTally()
        packet = read_packet(motor_id, address, size)
        for _ in range(repetitions):
            reply, elapsed = bus.exchange(packet, 1, READ_REPLY_TIMEOUT_SECONDS)
            tally.add(packet, reply, elapsed, kind_of_reply(reply, motor_id, size))
        entry = tally.as_dict()
        entry["address"] = address
        entry["size_asked"] = size
        result[name] = entry
    return result


def kind_of_place_in_a_sync_reply(packets: list[dict], index: int, asked_id: int, asked_size: int) -> str:
    if index >= len(packets):
        return "no_packet_in_this_place"
    packet = packets[index]
    if not packet["checksum_ok"]:
        return "wrong_checksum"
    if packet["id"] != asked_id:
        return f"packet_of_id_{packet['id']}_in_this_place"
    data_size = len(packet["data"])
    if data_size == asked_size:
        name = "data_of_the_size_asked"
    elif data_size == 0:
        name = "no_data"
    else:
        name = f"data_of_{data_size}_bytes"
    return f"{name} err=0x{packet['error']:02X}"


def measure_sync_read(bus: SerialBus, asked_ids: list[int], address: int, size: int, repetitions: int) -> dict:
    """SYNC READ of one register from several ids. Records, for each id asked, what stood in its place."""
    packet = sync_read_packet(asked_ids, address, size)
    timeout_seconds = READ_REPLY_TIMEOUT_SECONDS + 0.005 * len(asked_ids)
    sequences: dict[str, int] = {}
    kinds_by_asked_id: dict[str, dict[str, int]] = {str(asked_id): {} for asked_id in asked_ids}
    examples: list[str] = []
    reply_milliseconds = []
    for _ in range(repetitions):
        reply, elapsed = bus.exchange(packet, len(asked_ids), timeout_seconds)
        packets, leftover = split_status_packets(reply)
        sequence = " ".join(str(reply_packet["id"]) for reply_packet in packets)
        if len(leftover) > 0:
            sequence += " +bytes"
        sequences[sequence] = sequences.get(sequence, 0) + 1
        if len(packets) == len(asked_ids):
            reply_milliseconds.append(elapsed * 1000.0)
        for index, asked_id in enumerate(asked_ids):
            kind = kind_of_place_in_a_sync_reply(packets, index, asked_id, size)
            kinds = kinds_by_asked_id[str(asked_id)]
            kinds[kind] = kinds.get(kind, 0) + 1
        if len(examples) < EXAMPLES_KEPT_PER_REPLY_KIND:
            examples.append(f"sent {packet.hex(' ')} | received {hex_text_of(reply)}")
    _, median, largest = smallest_median_and_largest_of(reply_milliseconds)
    return {
        "asked_ids": asked_ids,
        "address": address,
        "size_asked": size,
        "requests": repetitions,
        "sequences_of_answering_ids": sequences,
        "kinds_by_asked_id": kinds_by_asked_id,
        "reply_ms_median": median,
        "reply_ms_max": largest,
        "examples": examples,
    }


def an_id_that_no_motor_has(found_ids: list[int]) -> int:
    for candidate in range(SCAN_LAST_ID, SCAN_FIRST_ID, -1):
        if candidate not in found_ids:
            return candidate
    return SCAN_LAST_ID


def measure_reads_on_port(bus: SerialBus, found_ids: list[int], port: dict) -> None:
    port["normal_reads"] = {}
    port["edge_reads"] = {}
    for position, motor_id in enumerate(found_ids, start=1):
        progress(f"{port['device']}: reads of motor id {motor_id} ({position} of {len(found_ids)})")
        port["normal_reads"][str(motor_id)] = measure_single_reads(
            bus, motor_id, NORMAL_READS, REPETITIONS_OF_NORMAL_READS
        )
        port["edge_reads"][str(motor_id)] = measure_single_reads(bus, motor_id, EDGE_READS, REPETITIONS_OF_EDGE_READS)
    progress(f"{port['device']}: sync reads")
    middle = len(found_ids) // 2
    silent_id = an_id_that_no_motor_has(found_ids)
    ids_with_a_silent_one = found_ids[:middle] + [silent_id] + found_ids[middle:]
    port["sync_reads"] = {
        "present_position_of_all": measure_sync_read(bus, found_ids, 56, 2, REPETITIONS_OF_SYNC_READS),
        "with_an_id_that_no_motor_has": measure_sync_read(
            bus, ids_with_a_silent_one, 56, 2, REPETITIONS_OF_SYNC_READS_WITH_A_SILENT_ID
        ),
        "zero_bytes": measure_sync_read(bus, found_ids, 56, 0, REPETITIONS_OF_EDGE_READS),
        "address_outside_the_table": measure_sync_read(bus, found_ids, 200, 2, REPETITIONS_OF_EDGE_READS),
    }
    port["ids_that_answer_a_ping_afterwards"] = [motor_id for motor_id in found_ids if answers_a_ping(bus, motor_id)]
    port["motors_afterwards"] = [state_of_motor(bus, motor_id) for motor_id in found_ids]


def by_id_name_of(device_path: str) -> str | None:
    for link in sorted(glob.glob("/dev/serial/by-id/*")):
        if os.path.realpath(link) == os.path.realpath(device_path):
            return os.path.basename(link)
    return None


def look_at_port(device_path: str, *, measure_reads: bool) -> dict:
    port: dict = {"device": device_path, "by_id": by_id_name_of(device_path), "open_error": None, "motors": []}
    try:
        bus = SerialBus(device_path)
    except OSError as error:
        port["open_error"] = f"{type(error).__name__}: {error.strerror}"
        return port
    try:
        unasked_bytes = bus.read_for(PASSIVE_LISTEN_SECONDS)
        port["bytes_heard_before_sending"] = len(unasked_bytes)
        if len(unasked_bytes) > 0:
            port["skipped"] = "another_program_is_talking_on_this_bus"
            return port
        progress(f"{device_path}: looking for motors (ids {SCAN_FIRST_ID} to {SCAN_LAST_ID})")
        found_ids = scan_for_motors(bus)
        port["adapter_echoes"] = bus.adapter_echoes
        port["ids_that_answer_a_ping"] = found_ids
        port["motors"] = [state_of_motor(bus, motor_id) for motor_id in found_ids]
        known_volts = [
            motor["present_voltage_tenths_of_a_volt"] / 10.0
            for motor in port["motors"]
            if motor["present_voltage_tenths_of_a_volt"] is not None
        ]
        if len(known_volts) > 0:
            port["supply_volts_median"] = round(statistics.median(known_volts), 1)
            is_follower = port["supply_volts_median"] >= FOLLOWER_SUPPLY_VOLTS_AT_LEAST
            if is_follower:
                port["arm_by_supply_voltage"] = "follower"
            else:
                port["arm_by_supply_voltage"] = "leader"
        if measure_reads and len(found_ids) > 0:
            measure_reads_on_port(bus, found_ids, port)
    finally:
        bus.close()
    return port


def output_of(command: list[str], timeout_seconds: float = 20.0) -> dict:
    """Run a read-only command; return its exit code and text. A missing program is reported, not raised."""
    try:
        finished = subprocess.run(command, capture_output=True, text=True, timeout=timeout_seconds, check=False)
    except FileNotFoundError:
        return {"exit_code": None, "text": "", "problem": "program_not_found"}
    except subprocess.TimeoutExpired:
        return {"exit_code": None, "text": "", "problem": "took_too_long"}
    return {"exit_code": finished.returncode, "text": finished.stdout.strip(), "problem": finished.stderr.strip()[:300]}


def first_line_of_file(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as text_file:
            return text_file.readline().strip()
    except OSError:
        return None


def system_facts() -> dict:
    disk = os.statvfs(os.path.expanduser("~"))
    memory = {}
    with open("/proc/meminfo", encoding="utf-8") as meminfo:
        for line in meminfo:
            name, _, rest = line.partition(":")
            if name in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                memory[name] = int(rest.split()[0]) // KIBIBYTES_PER_MEBIBYTE
    uptime_line = first_line_of_file("/proc/uptime")
    uptime_minutes = None
    if uptime_line is not None and uptime_line != "":
        uptime_seconds = float(uptime_line.split()[0])
        uptime_minutes = int(uptime_seconds // SECONDS_PER_MINUTE)
    return {
        "l4t_release": first_line_of_file("/etc/nv_tegra_release"),
        "os": output_of(["lsb_release", "-ds"])["text"],
        "machine": os.uname().machine,
        "python": sys.version.split()[0],
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "uptime_minutes": uptime_minutes,
        "home_disk_free_gib": round(disk.f_bavail * disk.f_frsize / BYTES_PER_GIBIBYTE, 1),
        "home_disk_total_gib": round(disk.f_blocks * disk.f_frsize / BYTES_PER_GIBIBYTE, 1),
        "memory_mib": memory,
        "groups": output_of(["id", "-nG"])["text"].split(),
    }


def details_of_container(container_name: str) -> dict | None:
    inspected = output_of(["docker", "inspect", container_name])
    if inspected["exit_code"] != 0:
        return None
    try:
        detail = json.loads(inspected["text"])[0]
    except (ValueError, IndexError):
        return None
    host_config = detail.get("HostConfig", {})
    mounts = [f"{mount.get('Source')} -> {mount.get('Destination')}" for mount in detail.get("Mounts", [])]
    running = bool(detail.get("State", {}).get("Running"))
    processes = []
    if running:
        top = output_of(["docker", "top", container_name, "-eo", "comm,args"])
        lines_without_the_header = top["text"].splitlines()[1:]
        for line in lines_without_the_header[:PROCESSES_LISTED_AT_MOST]:
            processes.append(line.strip()[:CHARACTERS_OF_A_PROCESS_SHOWN])
    devices_given = host_config.get("Devices")
    if devices_given is None:
        devices_given = []
    command_words = detail.get("Config", {}).get("Cmd")
    if command_words is None:
        command_words = []
    return {
        "name": container_name,
        "running": running,
        "mounts": mounts,
        "devices": [device.get("PathOnHost") for device in devices_given],
        "privileged": bool(host_config.get("Privileged")),
        "network_mode": host_config.get("NetworkMode"),
        "command": " ".join(command_words[:WORDS_OF_A_COMMAND_SHOWN]),
        "processes": processes,
    }


def docker_facts() -> dict:
    facts: dict = {}
    images = output_of(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}\t{{.Size}}\t{{.CreatedSince}}"])
    facts["problem"] = None
    if images["exit_code"] != 0:
        facts["problem"] = images["problem"]
        if facts["problem"] is None or facts["problem"] == "":
            facts["problem"] = "docker did not answer"
    facts["images"] = images["text"].splitlines()[:DOCKER_LINES_KEPT_AT_MOST]
    containers = output_of(["docker", "ps", "-a", "--format", "{{.Names}}\t{{.Image}}\t{{.Status}}"])
    facts["containers"] = containers["text"].splitlines()[:DOCKER_LINES_KEPT_AT_MOST]
    facts["container_details"] = []
    for line in facts["containers"]:
        detail = details_of_container(line.split("\t")[0])
        if detail is not None:
            facts["container_details"].append(detail)
    return facts


def folders_named(wanted_name: str, top_folders: list[str]) -> list[str]:
    """Folders with the given name under the top folders, searched a few levels deep."""
    found = []
    for top_folder in top_folders:
        top_depth = top_folder.rstrip("/").count("/")
        for current_folder, child_folders, _ in os.walk(top_folder, onerror=None):
            child_folders[:] = [name for name in child_folders if name not in FOLDERS_NOT_SEARCHED]
            if current_folder.count("/") - top_depth >= FOLDER_DEPTH_SEARCHED:
                child_folders[:] = []
            if os.path.basename(current_folder) == wanted_name and current_folder not in found:
                found.append(current_folder)
                child_folders[:] = []
    return found


def calibration_files(top_folders: list[str]) -> list[dict]:
    """LeRobot calibration files (JSON) under the home folder and under the folders given to containers."""
    files = []
    for calibration_folder in folders_named("calibration", top_folders):
        for path in sorted(glob.glob(os.path.join(calibration_folder, "**", "*.json"), recursive=True)):
            if len(files) >= FILES_LISTED_AT_MOST:
                break
            entry: dict = {"path": path, "bytes": os.path.getsize(path)}
            entry["modified_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(path)))
            try:
                with open(path, encoding="utf-8") as calibration_file:
                    content = json.load(calibration_file)
                if isinstance(content, dict):
                    entry["motors"] = {
                        name: values for name, values in content.items() if isinstance(values, dict) and "id" in values
                    }
            except (OSError, ValueError) as error:
                entry["problem"] = type(error).__name__
            files.append(entry)
    return files


def size_of_folder_mib(folder: str) -> float:
    total_bytes = 0
    for current_folder, _, file_names in os.walk(folder, onerror=None):
        for file_name in file_names:
            try:
                total_bytes += os.lstat(os.path.join(current_folder, file_name)).st_size
            except OSError:
                continue
    return round(total_bytes / 2**20, 1)


def dataset_folders(top_folders: list[str]) -> list[dict]:
    """LeRobot datasets: folders that hold meta/info.json."""
    datasets = []
    for top_folder in top_folders:
        top_depth = top_folder.rstrip("/").count("/")
        for current_folder, child_folders, _ in os.walk(top_folder, onerror=None):
            child_folders[:] = [name for name in child_folders if name not in FOLDERS_NOT_SEARCHED]
            if current_folder.count("/") - top_depth >= FOLDER_DEPTH_SEARCHED:
                child_folders[:] = []
            info_path = os.path.join(current_folder, "meta", "info.json")
            if not os.path.isfile(info_path) or len(datasets) >= FILES_LISTED_AT_MOST:
                continue
            child_folders[:] = []
            entry: dict = {"path": current_folder, "size_mib": size_of_folder_mib(current_folder)}
            try:
                with open(info_path, encoding="utf-8") as info_file:
                    info = json.load(info_file)
                for key in ("codebase_version", "robot_type", "total_episodes", "total_frames", "fps"):
                    entry[key] = info.get(key)
                entry["features"] = sorted(info.get("features", {}).keys())
            except (OSError, ValueError) as error:
                entry["problem"] = type(error).__name__
            if not any(known["path"] == entry["path"] for known in datasets):
                datasets.append(entry)
    return datasets


def git_folders(home: str) -> list[dict]:
    repositories = []
    for git_folder in sorted(
        glob.glob(os.path.join(home, "*", ".git")) + glob.glob(os.path.join(home, "*", "*", ".git"))
    ):
        folder = os.path.dirname(git_folder)
        head = output_of(["git", "-C", folder, "log", "-1", "--format=%h %cI"])
        branch = output_of(["git", "-C", folder, "rev-parse", "--abbrev-ref", "HEAD"])
        changed = output_of(["git", "-C", folder, "status", "--porcelain"])
        remote = output_of(["git", "-C", folder, "remote", "get-url", "origin"])
        repositories.append(
            {
                "path": folder,
                "branch": branch["text"],
                "head": head["text"],
                "files_changed": len(changed["text"].splitlines()),
                "origin": remote["text"].split("@")[-1],
            }
        )
    return repositories[:FILES_LISTED_AT_MOST]


def frame_rates_offered(file_descriptor: int, pixel_format: int, width: int, height: int) -> list[str]:
    """The frame rates a camera lists for one pixel format and size."""
    rates = []
    for index in range(ENTRIES_LISTED_AT_MOST):
        request = bytearray(struct.pack("<5I24s2I", index, pixel_format, width, height, 0, b"", 0, 0))
        try:
            fcntl.ioctl(file_descriptor, VIDIOC_ENUM_FRAMEINTERVALS, request)
        except OSError:
            break
        _, _, _, _, interval_type, interval, _, _ = struct.unpack("<5I24s2I", request)
        if interval_type != V4L2_FRMIVAL_TYPE_DISCRETE:
            rates.append("stepwise")
            break
        numerator, denominator = struct.unpack("<2I", interval[:8])
        if numerator == 0:
            rates.append("?")
        else:
            rates.append(f"{denominator / numerator:g}")
    return rates


def frame_sizes_offered(file_descriptor: int, pixel_format: int) -> dict:
    """The frame sizes a camera lists for one pixel format, each with its frame rates."""
    sizes: dict = {}
    for index in range(ENTRIES_LISTED_AT_MOST):
        request = bytearray(struct.pack("<3I24s2I", index, pixel_format, 0, b"", 0, 0))
        try:
            fcntl.ioctl(file_descriptor, VIDIOC_ENUM_FRAMESIZES, request)
        except OSError:
            break
        _, _, size_type, size, _, _ = struct.unpack("<3I24s2I", request)
        if size_type != V4L2_FRMSIZE_TYPE_DISCRETE:
            sizes["stepwise"] = []
            break
        width, height = struct.unpack("<2I", size[:8])
        sizes[f"{width}x{height}"] = frame_rates_offered(file_descriptor, pixel_format, width, height)
    return sizes


def modes_offered_by_camera(device_path: str) -> dict:
    """What a video device offers (pixel formats, sizes, frame rates), asked with listing ioctls only."""
    file_descriptor = os.open(device_path, os.O_RDWR | os.O_NONBLOCK)
    try:
        capability = bytearray(SIZE_OF_V4L2_CAPABILITY)
        fcntl.ioctl(file_descriptor, VIDIOC_QUERYCAP, capability)
        _, _, _, _, _, device_capabilities = struct.unpack("<16s32s32s3I", capability[:92])
        offers: dict = {"captures_video": bool(device_capabilities & V4L2_CAP_VIDEO_CAPTURE), "formats": {}}
        if not offers["captures_video"]:
            return offers
        for index in range(ENTRIES_LISTED_AT_MOST):
            request = bytearray(struct.pack("<3I32s2I12s", index, V4L2_BUF_TYPE_VIDEO_CAPTURE, 0, b"", 0, 0, b""))
            try:
                fcntl.ioctl(file_descriptor, VIDIOC_ENUM_FMT, request)
            except OSError:
                break
            _, _, _, _, pixel_format, _, _ = struct.unpack("<3I32s2I12s", request)
            four_characters = struct.pack("<I", pixel_format).decode("ascii", errors="replace")
            offers["formats"][four_characters] = frame_sizes_offered(file_descriptor, pixel_format)
        return offers
    finally:
        os.close(file_descriptor)


def camera_facts() -> list[dict]:
    cameras = []
    for device_path in sorted(glob.glob("/dev/video*")):
        node = os.path.basename(device_path)
        camera = {"device": device_path, "name": first_line_of_file(f"/sys/class/video4linux/{node}/name")}
        usb_folder = os.path.realpath(f"/sys/class/video4linux/{node}/device/..")
        vendor = first_line_of_file(os.path.join(usb_folder, "idVendor"))
        product = first_line_of_file(os.path.join(usb_folder, "idProduct"))
        vendor_is_known = vendor is not None and vendor != ""
        product_is_known = product is not None and product != ""
        camera["usb_id"] = None
        camera["usb_path"] = None
        if vendor_is_known and product_is_known:
            camera["usb_id"] = f"{vendor}:{product}"
        if vendor_is_known:
            camera["usb_path"] = os.path.basename(usb_folder)
        camera["usb_speed_mbps"] = first_line_of_file(os.path.join(usb_folder, "speed"))
        try:
            camera["offers"] = modes_offered_by_camera(device_path)
        except (OSError, struct.error) as error:
            camera["offers_problem"] = f"{type(error).__name__}: {error}"
        cameras.append(camera)
    return cameras


def ports_held_by_my_processes(device_paths: list[str]) -> dict:
    """Which of this user's processes have the port open (processes of other users cannot be seen without root)."""
    holders: dict = {path: [] for path in device_paths}
    device_of_real_path = {os.path.realpath(path): path for path in device_paths}
    for process_folder in glob.glob("/proc/[0-9]*"):
        if int(os.path.basename(process_folder)) == os.getpid():
            continue
        try:
            links = os.listdir(os.path.join(process_folder, "fd"))
        except OSError:
            continue
        for link in links:
            try:
                target = os.path.realpath(os.readlink(os.path.join(process_folder, "fd", link)))
            except OSError:
                continue
            if target in device_of_real_path:
                name = first_line_of_file(os.path.join(process_folder, "comm"))
                holders[device_of_real_path[target]].append(f"{os.path.basename(process_folder)} {name}")
    return holders


def reason_a_container_keeps_the_port(device_path: str, container_details: list[dict]) -> str | None:
    """A running container that can reach the port and runs a Python or LeRobot program may be using the bus."""
    for detail in container_details:
        if not detail["running"]:
            continue
        is_privileged = bool(detail["privileged"])
        was_given_the_device = device_path in detail["devices"]
        mounts_the_device = False
        for mount in detail["mounts"]:
            if mount.startswith("/dev ->") or mount.startswith(f"{device_path} ->"):
                mounts_the_device = True
        can_reach_the_port = is_privileged or was_given_the_device or mounts_the_device
        runs_a_robot_program = False
        for process in detail["processes"]:
            process_in_lower_case = process.lower()
            if "python" in process_in_lower_case or "lerobot" in process_in_lower_case:
                runs_a_robot_program = True
        if can_reach_the_port and runs_a_robot_program:
            return f"container_{detail['name']}_runs_a_python_or_lerobot_program"
    return None


def lerobot_image_among(docker_images: list[str]) -> str | None:
    """The LeRobot image that is already on this machine, as 'repository:tag'."""
    names = [line.split("\t")[0] for line in docker_images]
    for wanted_repository in REPOSITORIES_OF_THE_LEROBOT_IMAGE:
        for name in names:
            repository, _, tag = name.rpartition(":")
            if repository == wanted_repository and tag != "<none>":
                return name
    return None


def ports_read_inside_a_container(image: str, device_paths: list[str], *, measure_reads: bool) -> tuple[list, str]:
    """Runs the bus part of this script in a container that is given the serial ports. Returns (ports, problem)."""
    script_text = globals().get("SOURCE_TEXT")
    if script_text is None or script_text == "":
        return [], "the text of this script was not handed over"
    command = ["docker", "run", "--rm", "-i", "--network", "none"]
    for device_path in device_paths:
        command += ["--device", device_path]
    measure_reads_setting = "no"
    if measure_reads:
        measure_reads_setting = "yes"
    settings = {
        "SO101_ONLY_BUS": "yes",
        "SO101_PORTS": ",".join(device_paths),
        "SO101_MEASURE_READS": measure_reads_setting,
        "SO101_NORMAL_REPETITIONS": str(REPETITIONS_OF_NORMAL_READS),
        "SO101_SYNC_REPETITIONS": str(REPETITIONS_OF_SYNC_READS),
    }
    for name, value in settings.items():
        command += ["-e", f"{name}={value}"]
    command += [image, "python3", "-I", "-"]
    try:
        finished = subprocess.run(
            command,
            input=script_text,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            timeout=SECONDS_ALLOWED_FOR_THE_CONTAINER,
            check=False,
        )
    except FileNotFoundError:
        return [], "docker was not found"
    except subprocess.TimeoutExpired:
        return [], "the container took too long"
    if finished.returncode != 0:
        return [], f"docker run ended with exit code {finished.returncode}"
    try:
        return json.loads(finished.stdout)["ports"], ""
    except (ValueError, KeyError):
        return [], "the container did not return the expected JSON"


def read_denied_ports_through_a_container(ports: list[dict], docker_images: list[str], *, measure_reads: bool) -> None:
    """Replaces the entries of ports this user may not open by what a LeRobot container reads on them."""
    denied_paths = [port["device"] for port in ports if str(port.get("open_error", "")).startswith("PermissionError")]
    if len(denied_paths) == 0:
        return
    image = lerobot_image_among(docker_images)
    if image is None:
        problem = "no LeRobot image on this machine"
        ports_from_the_container = []
    else:
        progress(f"this user may not open {' '.join(denied_paths)}: reading inside a container of {image}")
        ports_from_the_container, problem = ports_read_inside_a_container(
            image, denied_paths, measure_reads=measure_reads
        )
    port_of_device = {port["device"]: port for port in ports_from_the_container}
    for index, port in enumerate(ports):
        if port["device"] not in denied_paths:
            continue
        if port["device"] in port_of_device:
            replacement = port_of_device[port["device"]]
            replacement["by_id"] = port.get("by_id")
            replacement["read_inside_a_container_of"] = image
            ports[index] = replacement
        else:
            port["container_problem"] = problem
            if problem is None or problem == "":
                port["container_problem"] = "the container did not report this port"


def main() -> None:
    chosen_ports = os.environ.get("SO101_PORTS", "")
    measure_reads = os.environ.get("SO101_MEASURE_READS", "yes") == "yes"
    if chosen_ports != "":
        device_paths = [path for path in chosen_ports.split(",") if path != ""]
    else:
        device_paths = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    if os.environ.get("SO101_ONLY_BUS", "no") == "yes":
        ports = [look_at_port(device_path, measure_reads=measure_reads) for device_path in device_paths]
        json.dump({"schema": 1, "ports": ports}, sys.stdout, ensure_ascii=True, indent=1)
        sys.stdout.write("\n")
        return
    home = os.path.expanduser("~")
    result: dict = {"schema": 1, "what": "so101 state and bus reads, read-only", "measure_reads": measure_reads}
    progress("system, docker, files, cameras")
    result["system"] = system_facts()
    result["docker"] = docker_facts()
    folders_given_to_containers = []
    for detail in result["docker"]["container_details"]:
        for mount in detail["mounts"]:
            source = mount.split(" -> ")[0]
            if source.startswith("/") and os.path.isdir(source) and not source.startswith(("/dev", "/proc", "/sys")):
                folders_given_to_containers.append(source)
    top_folders = [home] + [folder for folder in folders_given_to_containers if not folder.startswith(home)]
    result["calibration_files"] = calibration_files(top_folders)
    result["datasets"] = dataset_folders(top_folders)
    result["git_folders"] = git_folders(home)
    result["cameras"] = camera_facts()
    result["serial_devices"] = device_paths
    holders = ports_held_by_my_processes(device_paths)
    result["ports"] = []
    for device_path in device_paths:
        reason = reason_a_container_keeps_the_port(device_path, result["docker"]["container_details"])
        if len(holders[device_path]) > 0:
            result["ports"].append(
                {"device": device_path, "skipped": "one_of_my_processes_has_it_open", "holders": holders[device_path]}
            )
        elif reason is not None:
            result["ports"].append({"device": device_path, "skipped": reason})
        else:
            result["ports"].append(look_at_port(device_path, measure_reads=measure_reads))
    read_denied_ports_through_a_container(result["ports"], result["docker"]["images"], measure_reads=measure_reads)
    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    progress("done")
    json.dump(result, sys.stdout, ensure_ascii=True, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
