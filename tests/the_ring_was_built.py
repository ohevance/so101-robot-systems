"""C++로 빌드한 것이 있어야 도는 테스트가 함께 쓰는 물음 하나: 건너뛰어도 되는가."""

from __future__ import annotations

import os

from shared_pictures import NAME_OF_THE_LIBRARY, VARIABLE_WITH_THE_FOLDER, folder_of_the_build

REASON_TO_SKIP = "teleop_eval/picture_ring의 C++ 코드를 빌드하지 않았다"


def may_skip_the_ring() -> bool:
    """빌드한 폴더를 환경 변수로 알려 주었으면 건너뛰지 않는다. 그때 파일이 없으면 테스트가 실패해야 한다."""
    is_asked_for = VARIABLE_WITH_THE_FOLDER in os.environ
    is_built = (folder_of_the_build() / NAME_OF_THE_LIBRARY).is_file()
    return not is_asked_for and not is_built
