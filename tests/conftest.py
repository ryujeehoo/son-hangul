import pytest

from sonhangul.errors import SonError
from sonhangul.fonts import download_font

FONT = "nanum-pen"


@pytest.fixture(scope="session")
def font():
    """폰트 글씨체가 있어야 하는 테스트용. 내려받을 수 없으면 건너뛴다."""
    try:
        download_font(FONT, quiet=True)
    except SonError as exc:
        pytest.skip(f"폰트를 받을 수 없음: {exc}")
    return FONT
