import re

import sentext


def test_version_is_a_version() -> None:
    assert re.match(r"^\d+\.\d+\.\d+", sentext.__version__)
