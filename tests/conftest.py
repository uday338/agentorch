import pytest

from agentorch.core.context import Ctx
from agentorch.core.logs import get_logger


@pytest.fixture
def ctx():
    return Ctx(request_id="test", log=get_logger(request_id="test"))
