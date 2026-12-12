"""Turns the JSON of remote_read_state.py into a short text that fits in a chat message."""

from __future__ import annotations

import json
import sys

OK_KIND = "data_of_the_size_asked err=0x00"
VALUES_THAT_MAY_CHANGE_BETWEEN_TWO_READS = {
    "present_position",
    "present_voltage_tenths_of_a_volt",
    "present_temperature_celsius",
    "present_current",
    "status",
}
MOTOR_COLUMNS = [
    ("id", "id"),
    ("model", "model_number"),
    ("fw_major", "firmware_major_version"),
    ("fw_minor", "firmware_minor_version"),
    ("baud_index", "baud_rate_index"),
    ("return_delay", "return_delay_time"),
    ("min_limit", "min_angle_limit"),
    ("max_limit", "max_angle_limit"),
    ("homing_offset", "homing_offset"),
    ("mode", "operating_mode"),
    ("torque_on", "torque_enable"),
    ("lock", "lock"),
    ("goal", "goal_position"),
    ("position", "present_position"),
    ("volt_x10", "present_voltage_tenths_of_a_volt"),
    ("temp_c", "present_temperature_celsius"),
    ("status", "status"),
    ("current", "present_current"),
    ("p", "p_coefficient"),
    ("d", "d_coefficient"),
    ("i", "i_coefficient"),
    ("max_torque", "max_torque_limit"),
    ("torque_limit", "torque_limit"),
    ("protection_current", "protection_current"),
    ("acceleration", "acceleration"),
]
EXAMPLE_CHARACTERS_SHOWN = 400
FORMATS_SHOWN_PER_CAMERA = 6
SIZES_SHOWN_PER_FORMAT = 12


def text_of(value: object) -> str:
    if value is None:
        return "?"
    return str(value)


def text_or(text: str, text_when_empty: str) -> str:
    if text == "":
        return text_when_empty
    return text


def count_of(kind_and_count: tuple[str, int]) -> int:
    return kind_and_count[1]


def most_frequent_kind(kinds: dict) -> str | None:
    """The kind of reply that came most often (the first of them when several came equally often)."""
    most_frequent = None
    largest_count = 0
    for kind, count in kinds.items():
        if count > largest_count:
            most_frequent = kind
            largest_count = count
    return most_frequent


def kinds_text(kinds: dict) -> str:
    most_frequent_first = sorted(kinds.items(), key=count_of, reverse=True)
    return ", ".join(f"{kind}: {count}" for kind, count in most_frequent_first)


def add_counts(total: dict, kinds: dict) -> None:
    for kind, count in kinds.items():
        total[kind] = total.get(kind, 0) + count


def system_lines(result: dict) -> list[str]:
    system = result["system"]
    memory = system.get("memory_mib", {})
    return [
        f"measured {system.get('time_utc')} to {result.get('finished_utc')}"
        f" | read measurement: {result.get('measure_reads')}",
        f"system: {system.get('l4t_release')} | {system.get('os')} | {system.get('machine')}"
        f" | python {system.get('python')} | up {system.get('uptime_minutes')} min",
        f"disk: home {system.get('home_disk_free_gib')} of {system.get('home_disk_total_gib')} GiB free"
        f" | memory MiB: total {memory.get('MemTotal')} available {memory.get('MemAvailable')}"
        f" swap free {memory.get('SwapFree')} of {memory.get('SwapTotal')}",
        f"groups: {' '.join(system.get('groups', []))}",
    ]


def docker_lines(result: dict) -> list[str]:
    docker = result["docker"]
    lines = [
        f"docker images {len(docker['images'])}: " + " | ".join(line.replace("\t", " ") for line in docker["images"])
    ]
    if docker.get("problem") is not None:
        lines.append(f"docker problem: {docker['problem']}")
    if len(docker["containers"]) == 0:
        lines.append("containers: none")
    for line in docker["containers"]:
        lines.append("container: " + line.replace("\t", " | "))
    for detail in docker["container_details"]:
        lines.append(
            f"  {detail['name']}: running {detail['running']} | privileged {detail['privileged']}"
            f" | network {detail['network_mode']} | devices {text_or(' '.join(detail['devices']), 'none')}"
            f" | command {text_or(detail['command'], '-')}"
        )
        lines.append("    mounts: " + text_or(" ; ".join(detail["mounts"]), "none"))
        if len(detail["processes"]) > 0:
            lines.append("    processes: " + " ; ".join(detail["processes"]))
    return lines


def file_lines(result: dict) -> list[str]:
    lines = [f"calibration files {len(result['calibration_files'])}:"]
    for entry in result["calibration_files"]:
        lines.append(f"  {entry['path']} ({entry['bytes']} bytes, {entry['modified_utc']}) {entry.get('problem', '')}")
        motors = entry.get("motors", {})
        if len(motors) > 0:
            lines.append(
                "    "
                + " | ".join(
                    f"{name} id{values.get('id')} offset {values.get('homing_offset')}"
                    f" range {values.get('range_min')}..{values.get('range_max')} drive {values.get('drive_mode')}"
                    for name, values in motors.items()
                )
            )
    lines.append(f"datasets {len(result['datasets'])}:")
    for entry in result["datasets"]:
        lines.append(
            f"  {entry['path']} | {entry.get('codebase_version')} | {entry.get('robot_type')}"
            f" | {entry.get('total_episodes')} episodes {entry.get('total_frames')} frames {entry.get('fps')} fps"
            f" | {entry.get('size_mib')} MiB | {' '.join(entry.get('features', []))} {entry.get('problem', '')}"
        )
    lines.append(f"git folders {len(result['git_folders'])}:")
    for entry in result["git_folders"]:
        lines.append(
            f"  {entry['path']} | {entry['branch']} | {entry['head']} | files changed {entry['files_changed']}"
            f" | {entry['origin']}"
        )
    return lines


def offers_text(offers: dict) -> str:
    """Shortens what a camera offers to 'MJPG 640x480@30,15 1280x720@30 ; YUYV ...'."""
    captures_video = offers.get("captures_video", False)
    if captures_video is not True:
        return "(not a capture node)"
    parts = []
    formats_shown = list(offers["formats"].items())[:FORMATS_SHOWN_PER_CAMERA]
    for format_name, sizes in formats_shown:
        sizes_shown = list(sizes.items())[:SIZES_SHOWN_PER_FORMAT]
        shown = [f"{size}@{','.join(rates)}" for size, rates in sizes_shown]
        more = ""
        if len(sizes) > SIZES_SHOWN_PER_FORMAT:
            more = f" (+{len(sizes) - SIZES_SHOWN_PER_FORMAT} sizes)"
        parts.append(f"{format_name} {' '.join(shown)}{more}")
    if len(parts) == 0:
        return "(no formats listed)"
    return " ; ".join(parts)


def camera_lines(result: dict) -> list[str]:
    lines = [f"video devices {len(result['cameras'])}:"]
    for camera in result["cameras"]:
        if "offers" in camera:
            offers = offers_text(camera["offers"])
        else:
            offers = f"modes not read: {camera.get('offers_problem')}"
        lines.append(
            f'  {camera["device"]} "{camera.get("name")}" usb {camera.get("usb_id")} at {camera.get("usb_path")}'
            f" speed {camera.get('usb_speed_mbps')} | {offers}"
        )
    return lines


def motor_table_lines(motors: list[dict]) -> list[str]:
    lines = ["  " + " ".join(column for column, _ in MOTOR_COLUMNS)]
    for motor in motors:
        lines.append("  " + " ".join(text_of(motor.get(key)) for _, key in MOTOR_COLUMNS))
    return lines


def settings_changed_between(before: list[dict], after: list[dict]) -> list[str]:
    changes = []
    for motor_before, motor_after in zip(before, after, strict=False):
        for key, value in motor_before.items():
            if key in VALUES_THAT_MAY_CHANGE_BETWEEN_TWO_READS:
                continue
            if motor_after.get(key) != value:
                changes.append(f"id {motor_before['id']} {key} {value} -> {motor_after.get(key)}")
    return changes


def minority_reply_lines(reads_by_motor: dict) -> list[str]:
    """One line for every kind of reply that a motor gave less often than its usual kind, with one example."""
    lines = []
    for motor_id, entry in reads_by_motor.items():
        for name, read in entry.items():
            majority_kind = most_frequent_kind(read["kinds"])
            for kind, examples in read["examples"].items():
                if kind != majority_kind:
                    lines.append(
                        f"    minority reply, id {motor_id} {name}: {kind} x{read['kinds'][kind]}"
                        f" | {examples[0][:EXAMPLE_CHARACTERS_SHOWN]}"
                    )
    return lines


def single_read_lines(title: str, reads_by_motor: dict, *, with_examples: bool) -> list[str]:
    """One line per kind of read, with the counts of all motors added up, and the replies that were not plain data."""
    lines = []
    total_requests = 0
    total_kinds: dict = {}
    names: list[str] = []
    reads_of_the_first_motor: dict = {}
    if len(reads_by_motor) > 0:
        reads_of_the_first_motor = next(iter(reads_by_motor.values()))
        names = list(reads_of_the_first_motor.keys())
    per_read_lines = []
    for name in names:
        kinds_of_all_motors: dict = {}
        requests = 0
        medians = []
        maxima = []
        example = ""
        for entry in reads_by_motor.values():
            read = entry[name]
            requests += read["requests"]
            add_counts(kinds_of_all_motors, read["kinds"])
            if read["reply_ms_median"] is not None:
                medians.append(read["reply_ms_median"])
                maxima.append(read["reply_ms_max"])
            if example == "" and len(read["examples"]) > 0:
                examples_of_the_first_kind = next(iter(read["examples"].values()))
                example = examples_of_the_first_kind[0]
        any_read = reads_of_the_first_motor[name]
        timing = ""
        if len(medians) > 0:
            timing = f" | reply ms median {max(medians)} max {max(maxima)}"
        per_read_lines.append(
            f"    {name} (address {any_read['address']}, {any_read['size_asked']} bytes) x{requests}:"
            f" {kinds_text(kinds_of_all_motors)}{timing}"
        )
        if with_examples:
            per_read_lines.append(f"      example: {example[:EXAMPLE_CHARACTERS_SHOWN]}")
        total_requests += requests
        add_counts(total_kinds, kinds_of_all_motors)
    lines.append(f"  {title}: {total_requests} requests | {kinds_text(total_kinds)}")
    lines.extend(per_read_lines)
    lines.extend(minority_reply_lines(reads_by_motor))
    return lines


def sync_read_lines(sync_reads: dict) -> list[str]:
    lines = ["  sync reads:"]
    for name, entry in sync_reads.items():
        sequences = ", ".join(f"[{ids}] x{count}" for ids, count in entry["sequences_of_answering_ids"].items())
        lines.append(
            f"    {name} (ids {' '.join(str(asked) for asked in entry['asked_ids'])}; address {entry['address']},"
            f" {entry['size_asked']} bytes) x{entry['requests']}: answering ids in order: {sequences}"
            f" | reply ms median {entry['reply_ms_median']} max {entry['reply_ms_max']}"
        )
        kinds_of_places = "; ".join(
            f"place of {asked_id}: {kinds_text(kinds)}" for asked_id, kinds in entry["kinds_by_asked_id"].items()
        )
        lines.append(f"      {kinds_of_places}")
        if len(entry["examples"]) > 0:
            lines.append(f"      example: {entry['examples'][0][:EXAMPLE_CHARACTERS_SHOWN]}")
    return lines


def port_lines(port: dict) -> list[str]:
    lines = [f"port {port['device']} (by-id {port.get('by_id')}):"]
    if port.get("skipped") is not None:
        lines.append(f"  skipped: {port['skipped']} {' ; '.join(port.get('holders', []))}")
        return lines
    if port.get("open_error") is not None:
        lines.append(f"  could not open: {port['open_error']}")
        if port.get("container_problem") is not None:
            lines.append(f"  reading inside a container did not work: {port['container_problem']}")
        return lines
    if port.get("read_inside_a_container_of") is not None:
        lines.append(
            f"  read inside a container of {port['read_inside_a_container_of']} (this user may not open the port)"
        )
    ids = port.get("ids_that_answer_a_ping", [])
    lines.append(
        f"  ids that answer a ping: {text_or(' '.join(str(motor_id) for motor_id in ids), 'none')}"
        f" | supply {port.get('supply_volts_median')} V -> {port.get('arm_by_supply_voltage')}"
        f" | adapter echoes {port.get('adapter_echoes')}"
        f" | bytes heard before sending {port.get('bytes_heard_before_sending')}"
    )
    if len(port["motors"]) > 0:
        lines.extend(motor_table_lines(port["motors"]))
    if "normal_reads" in port:
        lines.extend(single_read_lines("normal reads", port["normal_reads"], with_examples=False))
        lines.extend(single_read_lines("edge reads", port["edge_reads"], with_examples=True))
        lines.extend(sync_read_lines(port["sync_reads"]))
        afterwards = port["ids_that_answer_a_ping_afterwards"]
        lines.append(f"  ids that answer a ping afterwards: {' '.join(str(motor_id) for motor_id in afterwards)}")
        changes = settings_changed_between(port["motors"], port["motors_afterwards"])
        settings_text = "same as before"
        if len(changes) > 0:
            settings_text = "CHANGED: " + "; ".join(changes)
        lines.append("  settings after the reads: " + settings_text)
    return lines


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as json_file:
        result = json.load(json_file)
    lines = system_lines(result) + docker_lines(result) + file_lines(result) + camera_lines(result)
    lines.append(f"serial devices: {text_or(' '.join(result['serial_devices']), 'none')}")
    for port in result["ports"]:
        lines.extend(port_lines(port))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
