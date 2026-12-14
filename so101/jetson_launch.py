"""Starts the SO-101 programs on the Jetson: the camera viewer and LeRobot teleoperation, each in a container.

The PC sends this file inside the ssh command (base64) and a small starter executes it with the Python that is
on the Jetson. On the Jetson it finds the two servo boards and the two cameras by where they are plugged in,
then replaces itself with `docker run`. The camera viewer part of this same file runs inside the container.

Python standard library only on the Jetson; the viewer inside the container also uses OpenCV (cv2), which the
LeRobot image has. Lines that start with RESULT are read by the script on the PC.
"""

from __future__ import annotations

import base64
import fcntl
import glob
import http.server
import json
import os
import shlex
import string
import struct
import subprocess
import sys
import threading
import time
import urllib.parse

LEROBOT_IMAGE = "lerobot-jetson:0.7.0-jp6.2"
LEROBOT_HOME_IN_THE_CONTAINER = "/root/.cache/huggingface/lerobot"
FOLLOWER_PORT_IN_THE_CONTAINER = "/dev/ttyFOLLOWER"
LEADER_PORT_IN_THE_CONTAINER = "/dev/ttyLEADER"
VIDIOC_QUERYCAP = 0x80685600
SIZE_OF_V4L2_CAPABILITY = 104
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
CAMERAS_EXPECTED = 2
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
CAMERA_FOURCC = "MJPG"
JPEG_QUALITY_OF_THE_VIEW = 70
EVERY_NTH_FRAME_GOES_TO_THE_VIEW = 3
SECONDS_OF_FRAMES_FOR_THE_RATE = 2.0
SECONDS_BEFORE_THE_VIEWER_STOPS_AFTER_A_CHOICE = 1.0
EXIT_CODE_WHEN_NOT_STARTED = 3
VIDEO_DEVICE_PREFIX = "/dev/video"
ROLES_FILE_NAME = "camera_roles.json"
SNAPSHOT_FOLDER_NAME = "camera_check"
HUB_USER_OF_THE_DATASETS = "ohevance"
TASK_TEXT = "Pick up the block and put it in the box."
SECONDS_ALLOWED_FOR_THE_CHECK = 600
MODELS_FOLDER_NAME = "so101_models"  # in the home folder of this machine: one folder per model, copied from the PC
MODELS_FOLDER_IN_THE_CONTAINER = "/models"
TORCH_CACHE_IN_THE_CONTAINER = "/root/.cache/torch"
SECONDS_ALLOWED_FOR_SETTING_A_FOLDER_ASIDE = 120
SECONDS_AT_THE_START_OF_AN_EPISODE_WITHOUT_THE_END_KEY = 2.0
# SSH_CONNECTION holds four fields: the address and port of the other side, then the address and port of this machine.
FIELD_OF_THIS_MACHINE_IN_SSH_CONNECTION = 2
CHARACTERS_OF_AN_ERROR_SHOWN = 200
CHARACTERS_OF_A_GUARD_ERROR_SHOWN = 150
FRAME_TIMES_NEEDED_FOR_A_RATE = 2
SECONDS_TO_WAIT_AFTER_A_FAILED_READ = 0.01
SECONDS_BETWEEN_LOOKS_FOR_A_NEW_PICTURE = 0.02
SECONDS_BETWEEN_POLLS_OF_THE_SERVER = 0.2
HOME_FOLDER_AS_SHOWN_IN_A_COMMAND = "~"
CHARACTERS_THAT_NEED_NO_QUOTES_IN_A_SHELL = string.ascii_letters + string.digits + "@%+=:,./-_~"


def result(text: str) -> None:
    print(f"RESULT {text}", flush=True)


def needs_no_quotes_in_a_shell(word: str) -> bool:
    if word == "":
        return False
    for character in word:
        if character not in CHARACTERS_THAT_NEED_NO_QUOTES_IN_A_SHELL:
            return False
    return True


def command_as_a_shell_line(command: list[str], home: str) -> str:
    """The command as one line that can be typed in a shell on this machine.

    A word that starts with the home folder is written with ~ instead, so that the line can be shown on a screen
    and kept in a record without the name of the account. The shell puts the home folder back for a word that
    starts with ~/ and has no quotes; a word that needs quotes for another reason keeps the ~ and would have to
    be edited before it is typed.
    """
    words = []
    for argument in command:
        shown_argument = argument
        if argument.startswith(home + "/"):
            shown_argument = HOME_FOLDER_AS_SHOWN_IN_A_COMMAND + argument[len(home) :]
        if needs_no_quotes_in_a_shell(shown_argument):
            words.append(shown_argument)
        else:
            words.append(shlex.quote(shown_argument))
    return " ".join(words)


def stop_before_starting(reason: str) -> None:
    result(f"not_started {reason}")
    sys.exit(EXIT_CODE_WHEN_NOT_STARTED)


def first_line_of_file(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as text_file:
            return text_file.readline().strip()
    except OSError:
        return None


def captures_video(device_path: str) -> bool:
    """Whether a video device is a capture node (each USB camera also has a metadata node that is not)."""
    try:
        file_descriptor = os.open(device_path, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        capability = bytearray(SIZE_OF_V4L2_CAPABILITY)
        fcntl.ioctl(file_descriptor, VIDIOC_QUERYCAP, capability)
        device_capabilities = struct.unpack("<I", capability[88:92])[0]
        return bool(device_capabilities & V4L2_CAP_VIDEO_CAPTURE)
    except OSError:
        return False
    finally:
        os.close(file_descriptor)


def cameras_by_usb_place() -> list[dict]:
    """The capture node of every USB camera with the USB place it is plugged into, in the order of the places."""
    cameras = []
    for device_path in sorted(glob.glob("/dev/video*")):
        node = os.path.basename(device_path)
        usb_folder = os.path.realpath(f"/sys/class/video4linux/{node}/device/..")
        if first_line_of_file(os.path.join(usb_folder, "idVendor")) is None:
            continue
        if captures_video(device_path):
            cameras.append({"device": device_path, "usb_place": os.path.basename(usb_folder)})
    return sorted(cameras, key=usb_place_of)


def usb_place_of(camera: dict) -> str:
    return camera["usb_place"]


def names_of_running_containers() -> list[str]:
    finished = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True, timeout=20, check=False
    )
    if finished.returncode != 0:
        stop_before_starting("docker_did_not_answer")
    return finished.stdout.split()


def stop_if_another_container_is_running() -> None:
    """Only one container may hold the arms and the cameras at a time."""
    running = names_of_running_containers()
    if len(running) > 0:
        stop_before_starting(f"another_container_is_running {' '.join(running)}")


def only_file_stem_in(folder: str) -> str:
    """The name (without .json) of the one calibration file in a folder."""
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    if len(files) != 1:
        stop_before_starting(f"expected_one_calibration_file_in {folder} found {len(files)}")
    return os.path.splitext(os.path.basename(files[0]))[0]


def real_device_of_board(by_id_name: str, arm: str) -> str:
    link = os.path.join("/dev/serial/by-id", by_id_name)
    if not os.path.exists(link):
        stop_before_starting(f"board_of_the_{arm}_is_not_connected")
    return os.path.realpath(link)


def starter_arguments(*, isolated: bool = True) -> list[str]:
    """python3 arguments that execute this same file inside a container.

    isolated=False starts python the way the lerobot-record program itself is started (no -I), so that LeRobot
    is found exactly as it is when the program is called by its name.
    """
    source_b64 = globals()["SOURCE_B64"]
    starter = (
        f"import base64; source_b64 = '{source_b64}'; "
        "exec(compile(base64.b64decode(source_b64).decode(), 'jetson_launch.py', 'exec'), "
        "{'__name__': '__main__', 'SOURCE_B64': source_b64})"
    )
    if isolated:
        return ["python3", "-I", "-c", starter]
    return ["python3", "-c", starter]


def start_camera_viewer() -> None:
    cameras = cameras_by_usb_place()
    if len(cameras) != CAMERAS_EXPECTED:
        stop_before_starting(f"expected_{CAMERAS_EXPECTED}_cameras found {len(cameras)}")
    stop_if_another_container_is_running()
    home = os.path.expanduser("~")
    port = os.environ.get("SO101_VIEW_PORT", "8101")
    fields_of_the_ssh_connection = os.environ.get("SSH_CONNECTION", "").split()
    command = ["docker", "run", "--rm", "-it", "--network", "host"]
    for camera in cameras:
        command += ["--device", camera["device"]]
    command += ["-v", f"{home}/so101:/so101"]
    command += ["-e", "SO101_INSIDE=viewer", "-e", f"SO101_CAMERAS_JSON={json.dumps(cameras)}"]
    command += ["-e", f"SO101_PAGE_B64={os.environ.get('SO101_PAGE_B64', '')}", "-e", f"SO101_VIEW_PORT={port}"]
    command += [LEROBOT_IMAGE] + starter_arguments()
    for camera in cameras:
        result(f"camera {camera['device']} usb_place {camera['usb_place']}")
    if len(fields_of_the_ssh_connection) > FIELD_OF_THIS_MACHINE_IN_SSH_CONNECTION:
        address_of_this_machine = fields_of_the_ssh_connection[FIELD_OF_THIS_MACHINE_IN_SSH_CONNECTION]
        print(f"OPEN http://{address_of_this_machine}:{port}/", flush=True)
    os.execvp("docker", command)


def camera_arguments_for_lerobot(home: str) -> tuple[list[str], str]:
    """docker --device arguments and the LeRobot cameras setting, from the roles saved by the camera viewer."""
    roles_path = os.path.join(home, "so101", ROLES_FILE_NAME)
    try:
        with open(roles_path, encoding="utf-8") as roles_file:
            roles = json.load(roles_file)
    except (OSError, ValueError):
        stop_before_starting("camera_roles_are_not_saved_yet")
    device_of_usb_place = {camera["usb_place"]: camera["device"] for camera in cameras_by_usb_place()}
    device_arguments = []
    settings = []
    for role in ("top", "wrist"):
        usb_place = roles[role]["usb_place"]
        if usb_place not in device_of_usb_place:
            stop_before_starting(f"camera_{role}_is_not_at_usb_place {usb_place}")
        device = device_of_usb_place[usb_place]
        number_text = device[len(VIDEO_DEVICE_PREFIX) :]
        if not device.startswith(VIDEO_DEVICE_PREFIX) or not number_text.isdigit():
            stop_before_starting(f"camera_{role}_has_an_unexpected_device_name {device}")
        device_arguments += ["--device", device]
        # The camera is given to LeRobot by its number, not by its path: OpenCV opens a path with whichever of its
        # backends takes it first (on this Jetson that was FFmpeg, which cannot set the format), a number with V4L2.
        settings.append(
            f"{role}: {{type: opencv, index_or_path: {int(number_text)}, width: {CAMERA_WIDTH},"
            f' height: {CAMERA_HEIGHT}, fps: {CAMERA_FPS}, fourcc: "{CAMERA_FOURCC}"}}'
        )
    return device_arguments, "{" + ", ".join(settings) + "}"


def start_teleoperation() -> None:
    home = os.path.expanduser("~")
    arms = boards_and_calibration_names(home)
    follower_device = arms["follower_device"]
    leader_device = arms["leader_device"]
    follower_id = arms["follower_id"]
    leader_id = arms["leader_id"]
    stop_if_another_container_is_running()
    command = ["docker", "run", "--rm", "-it"]
    command += ["--device", f"{follower_device}:{FOLLOWER_PORT_IN_THE_CONTAINER}"]
    command += ["--device", f"{leader_device}:{LEADER_PORT_IN_THE_CONTAINER}"]
    lerobot_arguments = [
        "lerobot-teleoperate",
        "--robot.type=so101_follower",
        f"--robot.port={FOLLOWER_PORT_IN_THE_CONTAINER}",
        f"--robot.id={follower_id}",
        "--teleop.type=so101_leader",
        f"--teleop.port={LEADER_PORT_IN_THE_CONTAINER}",
        f"--teleop.id={leader_id}",
        f"--fps={os.environ.get('SO101_FPS', str(CAMERA_FPS))}",
    ]
    if os.environ.get("SO101_WITH_CAMERAS", "no") == "yes":
        device_arguments, cameras_setting = camera_arguments_for_lerobot(home)
        command += device_arguments
        lerobot_arguments.append(f"--robot.cameras={cameras_setting}")
    seconds = os.environ.get("SO101_SECONDS", "")
    if seconds != "":
        lerobot_arguments.append(f"--teleop_time_s={seconds}")
    command += ["-v", f"{home}/so101:{LEROBOT_HOME_IN_THE_CONTAINER}", LEROBOT_IMAGE] + lerobot_arguments
    result(f"teleoperation follower {follower_device} id {follower_id} leader {leader_device} id {leader_id}")
    result("lerobot_command " + " ".join(lerobot_arguments))
    result("docker_command " + command_as_a_shell_line(command, home))
    os.execvp("docker", command)


def boards_and_calibration_names(home: str) -> dict:
    """The serial devices of the two boards and the names of the two calibration files."""
    return {
        "follower_device": real_device_of_board(os.environ.get("SO101_FOLLOWER_BY_ID", ""), "follower"),
        "leader_device": real_device_of_board(os.environ.get("SO101_LEADER_BY_ID", ""), "leader"),
        "follower_id": only_file_stem_in(os.path.join(home, "so101", "calibration", "robots", "so_follower")),
        "leader_id": only_file_stem_in(os.path.join(home, "so101", "calibration", "teleoperators", "so_leader")),
    }


def dataset_name_is_usable(name: str) -> bool:
    """A usable name is not empty and holds only letters, digits and underscores."""
    if name == "":
        return False
    for character in name:
        is_allowed = character.isalnum() or character == "_"
        if not is_allowed:
            return False
    return True


def last_line_of(text: str | None, text_when_there_is_no_line: str) -> str:
    if text is None:
        return text_when_there_is_no_line
    lines = text.strip().splitlines()
    if len(lines) == 0:
        return text_when_there_is_no_line
    return lines[-1]


def episodes_counted_in_info(dataset_folder: str) -> int | None:
    """Number of saved episodes that meta/info.json counts; None when the file cannot be read."""
    try:
        with open(os.path.join(dataset_folder, "meta", "info.json"), encoding="utf-8") as info_file:
            return int(json.load(info_file)["total_episodes"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def set_aside_dataset(home: str, dataset_name: str) -> str:
    """Renames a dataset folder so that a new dataset can be started under the same name. Nothing is deleted.

    Used for a folder that holds no saved episode (a recording that was cut before its first save: LeRobot can
    neither continue such a folder nor create a dataset where a folder already is), and when the operator asks
    to start over. The folder belongs to root (the container made it), so the renaming runs in a container.
    """
    new_name = f"{dataset_name}_set_aside_{time.strftime('%Y%m%d_%H%M%S')}"
    while os.path.exists(os.path.join(home, "so101", HUB_USER_OF_THE_DATASETS, new_name)):
        new_name += "_again"
    folder_of_datasets = f"{LEROBOT_HOME_IN_THE_CONTAINER}/{HUB_USER_OF_THE_DATASETS}"
    command = ["docker", "run", "--rm", "--network", "none", "-v", f"{home}/so101:{LEROBOT_HOME_IN_THE_CONTAINER}"]
    command += [LEROBOT_IMAGE, "mv", f"{folder_of_datasets}/{dataset_name}", f"{folder_of_datasets}/{new_name}"]
    try:
        finished = subprocess.run(
            command, capture_output=True, text=True, timeout=SECONDS_ALLOWED_FOR_SETTING_A_FOLDER_ASIDE, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        stop_before_starting(f"could_not_set_aside_the_dataset {type(error).__name__}")
    still_there = os.path.exists(os.path.join(home, "so101", HUB_USER_OF_THE_DATASETS, dataset_name))
    if finished.returncode != 0 or still_there:
        last_line = last_line_of(finished.stderr, "no message")[:CHARACTERS_OF_AN_ERROR_SHOWN]
        stop_before_starting(f"could_not_set_aside_the_dataset {last_line}")
    return new_name


def start_recording() -> None:
    home = os.path.expanduser("~")
    dataset_name = os.environ.get("SO101_DATASET_NAME", "")
    if not dataset_name_is_usable(dataset_name):
        stop_before_starting("dataset_name_is_not_usable")
    arms = boards_and_calibration_names(home)
    device_arguments, cameras_setting = camera_arguments_for_lerobot(home)
    stop_if_another_container_is_running()
    repo_id = f"{HUB_USER_OF_THE_DATASETS}/{dataset_name}"
    dataset_folder_on_this_machine = os.path.join(home, "so101", HUB_USER_OF_THE_DATASETS, dataset_name)
    continues_a_dataset = os.path.isfile(os.path.join(dataset_folder_on_this_machine, "meta", "info.json"))
    if os.path.isdir(dataset_folder_on_this_machine) and not continues_a_dataset:
        stop_before_starting(f"dataset_folder_exists_without_info {dataset_folder_on_this_machine}")
    episodes_already_saved: int | None = 0
    if continues_a_dataset:
        episodes_already_saved = episodes_counted_in_info(dataset_folder_on_this_machine)
    if episodes_already_saved is None:
        stop_before_starting(f"info_json_of_the_dataset_cannot_be_read {dataset_folder_on_this_machine}")
    starts_over = os.environ.get("SO101_START_OVER", "no") == "yes"
    if continues_a_dataset and (episodes_already_saved == 0 or starts_over):
        new_name = set_aside_dataset(home, dataset_name)
        result(f"set_aside dataset_with_{episodes_already_saved}_episodes renamed_to {new_name}")
        continues_a_dataset = False
        episodes_already_saved = 0
    disk = os.statvfs(home)
    command = ["docker", "run", "--rm", "-it"]
    command += ["--device", f"{arms['follower_device']}:{FOLLOWER_PORT_IN_THE_CONTAINER}"]
    command += ["--device", f"{arms['leader_device']}:{LEADER_PORT_IN_THE_CONTAINER}"]
    command += device_arguments
    lerobot_arguments = [
        "lerobot-record",
        "--robot.type=so101_follower",
        f"--robot.port={FOLLOWER_PORT_IN_THE_CONTAINER}",
        f"--robot.id={arms['follower_id']}",
        f"--robot.cameras={cameras_setting}",
        "--teleop.type=so101_leader",
        f"--teleop.port={LEADER_PORT_IN_THE_CONTAINER}",
        f"--teleop.id={arms['leader_id']}",
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={LEROBOT_HOME_IN_THE_CONTAINER}/{repo_id}",
        f"--dataset.single_task={TASK_TEXT}",
        f"--dataset.fps={CAMERA_FPS}",
        f"--dataset.num_episodes={int(os.environ.get('SO101_EPISODES', '2'))}",
        f"--dataset.episode_time_s={int(os.environ.get('SO101_EPISODE_SECONDS', '30'))}",
        f"--dataset.reset_time_s={int(os.environ.get('SO101_RESET_SECONDS', '15'))}",
        "--dataset.push_to_hub=false",
        "--dataset.no_stamp=true",
        "--dataset.rgb_encoder.vcodec=h264",
        "--dataset.streaming_encoding=false",
        "--play_sounds=false",
    ]
    if continues_a_dataset:
        lerobot_arguments.append("--resume=true")
    command += ["-v", f"{home}/so101:{LEROBOT_HOME_IN_THE_CONTAINER}", "-e", "SO101_INSIDE=record", LEROBOT_IMAGE]
    command += starter_arguments(isolated=False) + lerobot_arguments[1:]
    result(
        f"recording dataset {repo_id} continues {continues_a_dataset} episodes_already_saved {episodes_already_saved}"
        f" folder {dataset_folder_on_this_machine}"
    )
    result(f"disk_free_gib {disk.f_bavail * disk.f_frsize / 2**30:.1f}")
    result("lerobot_command " + " ".join(lerobot_arguments))
    os.execvp("docker", command)


class KeyGuard:
    """Changes how LeRobot's recording reacts to keys, for this run only (nothing in the image is changed).

    Without the guard, a right-arrow key that arrives while an episode is being saved is remembered and ends the
    next episode at its first step; LeRobot then stops with an error because that episode has no frame. And the
    next episode starts by itself as soon as the saving is over, whether the operator is ready or not.

    With the guard:
      - while an episode is being saved, the right and left keys do nothing (Esc still asks to stop);
      - after an episode is saved (or thrown away with the left key), recording waits until the right key is
        pressed, so the next episode starts at the moment the operator chooses;
      - during the first two seconds of an episode the right key does not end it (a key pressed twice, or held
        down, would otherwise end the episode it has just started).
    The guard prints lines that start with "RESULT guard"; the script on the PC turns them into guidance.
    """

    def __init__(
        self,
        episodes_wanted: int,
        control_of_lerobot: object,
        save_episode_of_lerobot: object,
        clear_episode_buffer_of_lerobot: object,
    ) -> None:
        self.episodes_wanted = episodes_wanted
        self.control_of_lerobot = control_of_lerobot
        self.save_episode_of_lerobot = save_episode_of_lerobot
        self.clear_episode_buffer_of_lerobot = clear_episode_buffer_of_lerobot
        self.phase = "recording"
        self.episodes_saved = 0
        self.stop_was_asked = False
        self.start_was_pressed = threading.Event()
        self.episode_started_at = time.monotonic()

    def wait_for_the_start_key(self, marker: str) -> None:
        self.start_was_pressed.clear()
        self.phase = "waiting"
        result(f"guard {marker}")
        while not self.start_was_pressed.wait(timeout=1.0):
            pass
        self.episode_started_at = time.monotonic()
        self.phase = "recording"

    def control(self, control: str, events: dict) -> None:
        """Takes the place of LeRobot's apply_recording_control: control is "right", "left" or "esc"."""
        if control == "esc":
            self.stop_was_asked = True
            self.control_of_lerobot(control, events)
            self.start_was_pressed.set()
        elif self.phase == "saving":
            result(f"guard key_ignored_while_saving {control}")
        elif self.phase == "waiting":
            if control == "right":
                self.start_was_pressed.set()
            else:
                result(f"guard key_ignored_while_waiting {control}")
        elif (
            control == "right"
            and self.seconds_into_the_episode() < SECONDS_AT_THE_START_OF_AN_EPISODE_WITHOUT_THE_END_KEY
        ):
            result(f"guard key_ignored_too_early {control}")
        else:
            self.control_of_lerobot(control, events)

    def seconds_into_the_episode(self) -> float:
        return time.monotonic() - self.episode_started_at

    def save_episode(self, dataset: object, *arguments: object, **options: object) -> object:
        self.phase = "saving"
        result("guard saving_started")
        try:
            returned = self.save_episode_of_lerobot(dataset, *arguments, **options)
        finally:
            self.phase = "recording"
        self.episodes_saved += 1
        result(f"guard saved {self.episodes_saved} of {self.episodes_wanted}")
        if self.episodes_saved < self.episodes_wanted and not self.stop_was_asked:
            self.wait_for_the_start_key("waiting_for_start")
        return returned

    def clear_episode_buffer(self, dataset: object, *arguments: object, **options: object) -> object:
        returned = self.clear_episode_buffer_of_lerobot(dataset, *arguments, **options)
        if not self.stop_was_asked:
            self.wait_for_the_start_key("waiting_after_discard")
        return returned


def install_the_key_guard(episodes_wanted: int) -> None:
    """Puts a KeyGuard between LeRobot's key handling, its saving and its throwing away of an episode."""
    # LeRobot is installed only inside the container, so it is imported here and not at the top of the file.
    import lerobot.utils.keyboard_input as keyboard_input
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    guard = KeyGuard(
        episodes_wanted,
        keyboard_input.apply_recording_control,
        LeRobotDataset.save_episode,
        LeRobotDataset.clear_episode_buffer,
    )

    def save_episode(dataset: object, *arguments: object, **options: object) -> object:
        return guard.save_episode(dataset, *arguments, **options)

    def clear_episode_buffer(dataset: object, *arguments: object, **options: object) -> object:
        return guard.clear_episode_buffer(dataset, *arguments, **options)

    keyboard_input.apply_recording_control = guard.control
    LeRobotDataset.save_episode = save_episode
    LeRobotDataset.clear_episode_buffer = clear_episode_buffer


def arguments_without_a_reset_time(arguments: list[str]) -> list[str]:
    """The key guard does the waiting between two episodes, so the reset time of LeRobot itself is set to 0."""
    changed_arguments = []
    for argument in arguments:
        if argument.startswith("--dataset.reset_time_s="):
            changed_arguments.append("--dataset.reset_time_s=0")
        else:
            changed_arguments.append(argument)
    return changed_arguments


def run_recording_inside_the_container() -> None:
    """Inside the LeRobot container: puts the key guard in, then runs the same main() that lerobot-record runs.

    When the guard is in, the pause LeRobot makes between episodes (the reset time) is set to 0, because the
    recording now waits for the operator's key instead. When the guard cannot be put in, the recording runs
    unchanged, with the reset time it was given.
    """
    arguments = sys.argv[1:]
    episodes_wanted = 0
    for argument in arguments:
        if argument.startswith("--dataset.num_episodes="):
            episodes_wanted = int(argument.split("=", 1)[1])
    try:
        install_the_key_guard(episodes_wanted)
    except Exception as error:  # whatever the reason, the recording itself must still run
        result(f"guard not_installed {type(error).__name__} {str(error)[:CHARACTERS_OF_A_GUARD_ERROR_SHOWN]}")
    else:
        arguments = arguments_without_a_reset_time(arguments)
        result("guard installed")
    from lerobot.scripts.lerobot_record import main as main_of_lerobot_record  # only inside the container

    sys.argv = ["lerobot-record", *arguments]
    main_of_lerobot_record()


def start_rollout() -> None:
    """Runs a trained policy on the follower arm once (lerobot-rollout, base strategy). The arm moves by itself.

    The policy runs on the GPU of this machine, so the container gets the NVIDIA runtime. The folder of models is
    read-only in the container. torchvision downloads the weights of the image backbone when the policy is built;
    they are kept in a folder on this machine so that the download happens once, not at every run.
    """
    home = os.path.expanduser("~")
    model_name = os.environ.get("SO101_MODEL_NAME", "")
    if not dataset_name_is_usable(model_name):
        stop_before_starting("model_name_is_not_usable")
    if not os.path.isfile(os.path.join(home, MODELS_FOLDER_NAME, model_name, "pretrained_model", "config.json")):
        stop_before_starting(f"model_is_not_on_this_machine {model_name}")
    follower_device = real_device_of_board(os.environ.get("SO101_FOLLOWER_BY_ID", ""), "follower")
    follower_id = only_file_stem_in(os.path.join(home, "so101", "calibration", "robots", "so_follower"))
    device_arguments, cameras_setting = camera_arguments_for_lerobot(home)
    stop_if_another_container_is_running()
    seconds = int(os.environ.get("SO101_ROLLOUT_SECONDS", "40"))
    torch_cache_on_this_machine = os.path.join(home, MODELS_FOLDER_NAME, "torch_cache")
    os.makedirs(torch_cache_on_this_machine, exist_ok=True)
    command = ["docker", "run", "--rm", "-it", "--runtime", "nvidia", "-e", "NVIDIA_VISIBLE_DEVICES=all"]
    command += ["--device", f"{follower_device}:{FOLLOWER_PORT_IN_THE_CONTAINER}"]
    command += device_arguments
    command += ["-v", f"{home}/so101:{LEROBOT_HOME_IN_THE_CONTAINER}"]
    command += ["-v", f"{home}/{MODELS_FOLDER_NAME}:{MODELS_FOLDER_IN_THE_CONTAINER}:ro"]
    command += ["-v", f"{torch_cache_on_this_machine}:{TORCH_CACHE_IN_THE_CONTAINER}"]
    lerobot_arguments = [
        "lerobot-rollout",
        "--strategy.type=base",
        f"--policy.path={MODELS_FOLDER_IN_THE_CONTAINER}/{model_name}/pretrained_model",
        "--robot.type=so101_follower",
        f"--robot.port={FOLLOWER_PORT_IN_THE_CONTAINER}",
        f"--robot.id={follower_id}",
        f"--robot.cameras={cameras_setting}",
        f"--task={TASK_TEXT}",
        f"--duration={seconds}",
        f"--fps={CAMERA_FPS}",
        "--play_sounds=false",
    ]
    command += [LEROBOT_IMAGE] + lerobot_arguments
    result(f"rollout model {model_name} seconds {seconds}")
    result("lerobot_command " + " ".join(lerobot_arguments))
    result("docker_command " + command_as_a_shell_line(command, home))
    os.execvp("docker", command)


def check_dataset() -> None:
    """Runs the dataset check (a script the PC sent along) inside a container that sees the datasets read-only."""
    home = os.path.expanduser("~")
    dataset_name = os.environ.get("SO101_DATASET_NAME", "")
    if not dataset_name_is_usable(dataset_name):
        stop_before_starting("dataset_name_is_not_usable")
    check_script = base64.b64decode(os.environ.get("SO101_CHECK_B64", "")).decode("utf-8")
    if check_script == "":
        stop_before_starting("the_check_script_was_not_sent")
    dataset_folder = f"{LEROBOT_HOME_IN_THE_CONTAINER}/{HUB_USER_OF_THE_DATASETS}/{dataset_name}"
    command = ["docker", "run", "--rm", "-i", "--network", "none"]
    command += ["-v", f"{home}/so101:{LEROBOT_HOME_IN_THE_CONTAINER}:ro"]
    command += ["-e", f"SO101_DATASET_FOLDER={dataset_folder}", LEROBOT_IMAGE, "python3", "-I", "-"]
    try:
        finished = subprocess.run(
            command, input=check_script, text=True, timeout=SECONDS_ALLOWED_FOR_THE_CHECK, check=False
        )
    except subprocess.TimeoutExpired:
        stop_before_starting("the_check_took_too_long")
    sys.exit(finished.returncode)


class CameraReader(threading.Thread):
    """Reads one camera all the time, keeps the newest picture as JPEG and counts the frames."""

    def __init__(self, camera: dict) -> None:
        super().__init__(daemon=True)
        import cv2  # only inside the container: the Jetson itself has no OpenCV for this Python

        self.cv2 = cv2
        self.camera = camera
        self.capture = cv2.VideoCapture(camera["device"], cv2.CAP_V4L2)
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*CAMERA_FOURCC))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.capture.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        fourcc_code = int(self.capture.get(cv2.CAP_PROP_FOURCC))
        self.actual = {
            "opened": bool(self.capture.isOpened()),
            "fourcc": "".join(chr((fourcc_code >> (8 * index)) & 0xFF) for index in range(4)),
            "width": int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps_setting": self.capture.get(cv2.CAP_PROP_FPS),
        }
        self.lock = threading.Lock()
        self.newest_jpeg = b""
        self.newest_frame = None
        self.jpeg_number = 0
        self.frame_times: list[float] = []
        self.frames = 0
        self.failed_reads = 0
        self.longest_gap_seconds = 0.0
        self.stopping = False

    def run(self) -> None:
        while not self.stopping:
            read_ok, frame = self.capture.read()
            now = time.monotonic()
            if not read_ok:
                self.failed_reads += 1
                time.sleep(SECONDS_TO_WAIT_AFTER_A_FAILED_READ)
                continue
            with self.lock:
                if len(self.frame_times) > 0:
                    self.longest_gap_seconds = max(self.longest_gap_seconds, now - self.frame_times[-1])
                self.frame_times.append(now)
                self.frame_times = [
                    frame_time for frame_time in self.frame_times if now - frame_time <= SECONDS_OF_FRAMES_FOR_THE_RATE
                ]
                self.frames += 1
                self.newest_frame = frame
                if self.frames % EVERY_NTH_FRAME_GOES_TO_THE_VIEW == 0:
                    quality = [self.cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY_OF_THE_VIEW]
                    encoded_ok, encoded = self.cv2.imencode(".jpg", frame, quality)
                    if encoded_ok:
                        self.newest_jpeg = encoded.tobytes()
                        self.jpeg_number += 1
        self.capture.release()

    def frames_per_second(self) -> float:
        with self.lock:
            if len(self.frame_times) < FRAME_TIMES_NEEDED_FOR_A_RATE:
                return 0.0
            return (len(self.frame_times) - 1) / (self.frame_times[-1] - self.frame_times[0])

    def save_picture(self, path: str) -> bool:
        with self.lock:
            frame = self.newest_frame
        if frame is None:
            return False
        was_written = self.cv2.imwrite(path, frame)
        return bool(was_written)


class Viewer:
    """Web page with the live pictures of the two cameras and a button that saves which one is on the wrist."""

    def __init__(self, cameras: list[dict], page_html: str, port: int) -> None:
        self.readers = [CameraReader(camera) for camera in cameras]
        self.page_html = page_html
        self.chosen_wrist_index: int | None = None
        self.started = time.monotonic()
        self.server = http.server.ThreadingHTTPServer(("0.0.0.0", port), self.handler_class())
        self.server.daemon_threads = True

    def handler_class(self) -> type:
        viewer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_arguments: object) -> None:
                return

            def send_text(self, text: str, content_type: str) -> None:
                body = text.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802  (http.server calls the method by this name)
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/":
                    self.send_text(viewer.page(), "text/html; charset=utf-8")
                elif parsed.path == "/stats":
                    self.send_text(json.dumps(viewer.stats()), "application/json")
                elif parsed.path.startswith("/stream/"):
                    viewer.stream(self, parsed.path.rsplit("/", 1)[1])
                elif parsed.path == "/choose":
                    wrist = urllib.parse.parse_qs(parsed.query).get("wrist", [""])[0]
                    self.send_text(json.dumps(viewer.choose(wrist)), "application/json")
                else:
                    self.send_error(404)

        return Handler

    def page(self) -> str:
        html = self.page_html
        for index, reader in enumerate(self.readers):
            html = html.replace(f"__USB_PLACE_{index}__", reader.camera["usb_place"])
        return html

    def stats(self) -> dict:
        return {
            "fps": [round(reader.frames_per_second(), 1) for reader in self.readers],
            "frames": [reader.frames for reader in self.readers],
            "chosen_wrist_index": self.chosen_wrist_index,
        }

    def stream(self, handler: http.server.BaseHTTPRequestHandler, index_text: str) -> None:
        if not index_text.isdigit() or int(index_text) >= len(self.readers):
            handler.send_error(404)
            return
        reader = self.readers[int(index_text)]
        handler.send_response(200)
        handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        sent_number = -1
        try:
            while not reader.stopping:
                with reader.lock:
                    jpeg_number = reader.jpeg_number
                    jpeg = reader.newest_jpeg
                if jpeg_number == sent_number or len(jpeg) == 0:
                    time.sleep(SECONDS_BETWEEN_LOOKS_FOR_A_NEW_PICTURE)
                    continue
                sent_number = jpeg_number
                handler.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                handler.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                handler.wfile.write(jpeg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            return

    def choose(self, wrist_text: str) -> dict:
        if not wrist_text.isdigit() or int(wrist_text) >= len(self.readers):
            return {"saved": False, "problem": "unknown camera"}
        wrist_index = int(wrist_text)
        top_index = 1 - wrist_index
        os.makedirs(f"/so101/{SNAPSHOT_FOLDER_NAME}", exist_ok=True)
        saved_pictures = {
            role: self.readers[index].save_picture(f"/so101/{SNAPSHOT_FOLDER_NAME}/{role}.jpg")
            for role, index in (("wrist", wrist_index), ("top", top_index))
        }
        roles = {
            "wrist": {"usb_place": self.readers[wrist_index].camera["usb_place"]},
            "top": {"usb_place": self.readers[top_index].camera["usb_place"]},
            "mode": {"fourcc": CAMERA_FOURCC, "width": CAMERA_WIDTH, "height": CAMERA_HEIGHT, "fps": CAMERA_FPS},
            "chosen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pictures_saved": saved_pictures,
        }
        with open(f"/so101/{ROLES_FILE_NAME}", "w", encoding="utf-8") as roles_file:
            json.dump(roles, roles_file, indent=1)
        self.chosen_wrist_index = wrist_index
        threading.Timer(SECONDS_BEFORE_THE_VIEWER_STOPS_AFTER_A_CHOICE, self.server.shutdown).start()
        return {"saved": True, "roles": roles}

    def run(self) -> None:
        for reader in self.readers:
            reader.start()
        try:
            self.server.serve_forever(poll_interval=SECONDS_BETWEEN_POLLS_OF_THE_SERVER)
        except KeyboardInterrupt:
            pass
        seconds_watched = time.monotonic() - self.started
        for index, reader in enumerate(self.readers):
            reader.stopping = True
            mean_rate = 0.0
            if seconds_watched > 0:
                mean_rate = reader.frames / seconds_watched
            result(
                f"viewed camera_{index} usb_place {reader.camera['usb_place']} device {reader.camera['device']}"
                f" opened {reader.actual['opened']} fourcc {reader.actual['fourcc']}"
                f" size {reader.actual['width']}x{reader.actual['height']} fps_setting {reader.actual['fps_setting']:g}"
                f" frames {reader.frames} seconds {seconds_watched:.1f} mean_fps {mean_rate:.2f}"
                f" last_fps {reader.frames_per_second():.2f} longest_gap_ms {reader.longest_gap_seconds * 1000:.0f}"
                f" failed_reads {reader.failed_reads}"
            )
        if self.chosen_wrist_index is None:
            result("roles not_chosen")
        else:
            wrist = self.readers[self.chosen_wrist_index].camera["usb_place"]
            top = self.readers[1 - self.chosen_wrist_index].camera["usb_place"]
            result(f"roles wrist usb_place {wrist} top usb_place {top} saved /so101/{ROLES_FILE_NAME}")
        for reader in self.readers:
            reader.join(timeout=2)


def run_viewer_inside_the_container() -> None:
    cameras = json.loads(os.environ["SO101_CAMERAS_JSON"])
    page_html = base64.b64decode(os.environ.get("SO101_PAGE_B64", "")).decode("utf-8")
    Viewer(cameras, page_html, int(os.environ.get("SO101_VIEW_PORT", "8101"))).run()


def main() -> None:
    if os.environ.get("SO101_INSIDE", "") == "viewer":
        run_viewer_inside_the_container()
        return
    if os.environ.get("SO101_INSIDE", "") == "record":
        run_recording_inside_the_container()
        return
    action = os.environ.get("SO101_ACTION", "")
    if action == "cameras":
        start_camera_viewer()
    elif action == "teleop":
        start_teleoperation()
    elif action == "record":
        start_recording()
    elif action == "rollout":
        start_rollout()
    elif action == "check":
        check_dataset()
    else:
        stop_before_starting(f"unknown_action {action}")


if __name__ == "__main__":
    main()
