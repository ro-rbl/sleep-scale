from __future__ import annotations

from sleep_scale.models import Task

from .part0_warmup import TASKS_PART0
from .part1 import TASKS_PART1
from .part2 import TASKS_PART2

TASKS: list[Task] = [*TASKS_PART0, *TASKS_PART1, *TASKS_PART2]
