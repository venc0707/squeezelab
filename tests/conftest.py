"""Общие настройки тестов: переменные окружения проекта не должны влиять на результат.

На сервере в сессии обычно экспортирована SQUEEZELAB_DATA_DIR, и без этой фикстуры тесты, которые
ждут значение по умолчанию (например, вывод `config check`), падали бы только там.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

PROJECT_ENV = ("SQUEEZELAB_DATA_DIR", "SQUEEZELAB_CONFIG_DIR")


@pytest.fixture(autouse=True)
def _isolate_project_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in PROJECT_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    """Команды CLI настраивают корневой логгер на поток, который pytest закрывает после теста."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
