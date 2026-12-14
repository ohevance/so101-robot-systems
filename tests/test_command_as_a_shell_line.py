import shlex

import jetson_launch

HOME_OF_THE_TEST = "/standin_home/operator"
CAMERAS_SETTING = '{top: {type: opencv, index_or_path: 0, fourcc: "MJPG"}}'
TASK_TEXT_WITH_SPACES = "Pick up the block and put it in the box."


def rollout_like_command() -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        "--device",
        "/dev/ttyACM0:/dev/ttyFOLLOWER",
        "-v",
        f"{HOME_OF_THE_TEST}/so101:/root/.cache/huggingface/lerobot",
        "-v",
        f"{HOME_OF_THE_TEST}/so101_models:/models:ro",
        "lerobot-jetson:0.7.0-jp6.2",
        "lerobot-rollout",
        f"--robot.cameras={CAMERAS_SETTING}",
        f"--task={TASK_TEXT_WITH_SPACES}",
        "--duration=40",
    ]


def test_the_home_folder_is_written_as_a_tilde() -> None:
    line = jetson_launch.command_as_a_shell_line(rollout_like_command(), HOME_OF_THE_TEST)
    assert HOME_OF_THE_TEST not in line
    assert " -v ~/so101:/root/.cache/huggingface/lerobot " in line
    assert " -v ~/so101_models:/models:ro " in line


def test_plain_words_get_no_quotes() -> None:
    line = jetson_launch.command_as_a_shell_line(rollout_like_command(), HOME_OF_THE_TEST)
    assert line.startswith("docker run --rm --device /dev/ttyACM0:/dev/ttyFOLLOWER -v ")
    assert line.endswith(" --duration=40")


def test_a_shell_reads_the_line_back_as_the_same_words() -> None:
    command = rollout_like_command()
    line = jetson_launch.command_as_a_shell_line(command, HOME_OF_THE_TEST)
    words_read_back = shlex.split(line)
    words_with_the_home_folder_back = []
    for word in words_read_back:
        if word.startswith("~/"):
            words_with_the_home_folder_back.append(HOME_OF_THE_TEST + word[1:])
        else:
            words_with_the_home_folder_back.append(word)
    assert words_with_the_home_folder_back == command


def test_the_home_folder_in_the_middle_of_a_word_is_left_alone() -> None:
    command = ["echo", f"--path=x{HOME_OF_THE_TEST}/so101"]
    line = jetson_launch.command_as_a_shell_line(command, HOME_OF_THE_TEST)
    assert line == f"echo --path=x{HOME_OF_THE_TEST}/so101"


def test_an_empty_word_is_quoted() -> None:
    assert jetson_launch.needs_no_quotes_in_a_shell("") is False
    assert jetson_launch.command_as_a_shell_line(["echo", ""], HOME_OF_THE_TEST) == "echo ''"


def test_a_word_with_a_space_or_a_brace_needs_quotes() -> None:
    assert jetson_launch.needs_no_quotes_in_a_shell("--duration=40") is True
    assert jetson_launch.needs_no_quotes_in_a_shell("two words") is False
    assert jetson_launch.needs_no_quotes_in_a_shell("{top:") is False
