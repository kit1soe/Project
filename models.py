"""
ООП-модель нейронного самомаршрутизирующегося преобразователя (НС АЦП).

Здесь хранятся состояния нейронов и заявок, общий ход такта и история.
Геометрия трёх топологий вынесена в topologies.py.
"""

from __future__ import annotations
import abc
import copy
import random
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

class NeuronState(Enum):
    FREE = "Свободен"
    BUSY = "Занят"
    FAULTY = "Неисправен"
    EXHAUSTED = "Завершен"


class RequestStatus(Enum):
    PENDING = "Ожидание"
    IN_PROGRESS = "В обработке"
    COMPLETED = "Завершена"
    REJECTED = "Отказ"


class PlayState(Enum):
    STOPPED = "Остановлено"
    PLAYING = "Воспроизведение"
    PAUSED = "Пауза"
    FINISHED = "Завершено"


class ArrivalMode(str, Enum):
    """Способ поступления заявок во входной слой."""

    DETERMINISTIC = "deterministic"
    POISSON = "poisson"


@dataclass(frozen=True)
class PoissonRequestGenerator:
    """Генератор дискретного расписания заявок из пуассоновского потока.

    ``rate`` задаётся в заявках на такт. Межприходящие интервалы сначала
    выбираются как экспоненциальные, а затем округляются вверх до целого
    такта. Поэтому несколько заявок могут прийти на одном такте, как и в
    настоящем пуассоновском процессе.
    """

    rate: float
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.rate <= 0:
            raise ValueError("Интенсивность пуассоновского потока должна быть больше нуля")

    def schedule(self, total_requests: int, start_tick: int = 1) -> Dict[int, int]:
        if total_requests < 0:
            raise ValueError("Количество заявок не может быть отрицательным")
        if start_tick < 1:
            raise ValueError("Первый такт генерации должен быть положительным")

        rng = random.Random(self.seed)
        schedule: Dict[int, int] = {}
        elapsed = float(start_tick - 1)
        for _ in range(total_requests):
            elapsed += rng.expovariate(self.rate)
            tick = max(start_tick, math.ceil(elapsed))
            schedule[tick] = schedule.get(tick, 0) + 1
        return schedule


class Request:
    PALETTE = [
        "#00BCD4", "#4CAF50", "#FF9800", "#E91E63",
        "#9C27B0", "#3F51B5", "#009688", "#FF5722",
        "#795548", "#607D8B", "#FFC107", "#8BC34A"
    ]

    def __init__(
        self,
        request_id: int,
        q_required: int = 4,
        input_neuron_index: Optional[Tuple[int, int]] = (0, 0),
        created_at_tick: int = 0
    ):
        self.id: int = request_id
        self.q_required: int = q_required
        self.q_remaining: int = q_required
        self.service_time: int = 3 * q_required + 2
        self.remaining_service_time: int = self.service_time
        self.waiting_ticks: int = 0
        self.input_neuron_index = input_neuron_index
        self.origin_col = input_neuron_index[1] if input_neuron_index is not None else None
        self.created_at_tick: int = created_at_tick

        self.status: RequestStatus = RequestStatus.IN_PROGRESS
        self.path: List[Tuple[int, int]] = []
        self.transit_path: List[Tuple[int, int]] = []
        self.output_neuron: Optional[Tuple[int, int]] = None
        self.color: str = self.PALETTE[(request_id - 1) % len(self.PALETTE)]
        self.completed_at_tick: Optional[int] = None
        self.rejection_reason: Optional[str] = None

    def attach_to_neuron(self, row: int, col: int, *, transit: bool = False) -> None:
        self.path.append((row, col))
        if transit:
            self.transit_path.append((row, col))
        elif self.q_remaining > 0:
            self.q_remaining -= 1

    def mark_completed(self, tick: int) -> None:
        self.status = RequestStatus.COMPLETED
        self.completed_at_tick = tick
        self.remaining_service_time = 0

    def mark_rejected(self, tick: int, reason: str = "") -> None:
        self.status = RequestStatus.REJECTED
        self.completed_at_tick = tick
        self.rejection_reason = reason

    def is_finished(self) -> bool:
        return self.status in (RequestStatus.COMPLETED, RequestStatus.REJECTED)

    def is_pipeline_built(self) -> bool:
        return self.q_remaining == 0

    def get_path_string(self) -> str:
        transit = set(self.transit_path)
        return " -> ".join(f"[{row},{col}]" + (" (транзит)" if (row, col) in transit else "")
                           for row, col in self.path)

    def __repr__(self) -> str:
        return f"<Request #{self.id} q={self.q_required} rem={self.q_remaining} status={self.status.value}>"


class Neuron:
    def __init__(self, row: int, col: int, *, is_output: bool = False, protect_output: bool = True):
        self.row: int = row
        self.col: int = col
        self.address: Tuple[int, int] = (row, col)
        self.is_output = is_output
        self.output_protected = is_output and protect_output
        self.is_operational: bool = True
        self.pending_fault: bool = False
        # На входном нейроне выключается только источник заявок. Сам нейрон
        # остаётся исправным и завершает уже принятую заявку.
        self.input_stream_enabled: bool = True
        self.state: NeuronState = NeuronState.FREE
        self.remaining_time: int = 0
        self.current_request: Optional[Request] = None
        self.transit_request: Optional[Request] = None
        self.q_stage: int = 0
        self.processed_requests_count: int = 0
        self.unprocessed_requests_count: int = 0
        self.trail_color: Optional[str] = None
        self.trail_request_id: Optional[int] = None
        self.has_computed: bool = False

    def can_accept(self, single_use: bool = False) -> bool:
        if not self.is_operational or self.pending_fault or (self.row == 0 and not self.input_stream_enabled):
            return False
        if single_use and self.has_computed:
            return False
        return self.state == NeuronState.FREE or (
            self.transit_request is not None and self.current_request is None and not self.is_output
        )

    def can_transmit(self) -> bool:
        return (self.is_operational and not self.pending_fault and self.transit_request is None
                and self.state in (NeuronState.FREE, NeuronState.BUSY)
                and not (self.is_output and self.current_request is not None))

    def active_request_ids(self) -> str:
        return ", ".join(f"#{request.id}" for request in (self.current_request, self.transit_request) if request)

    def accept_transit(self, request: Request) -> bool:
        if not self.can_transmit():
            return False
        self.state = NeuronState.BUSY
        self.transit_request = request
        request.attach_to_neuron(self.row, self.col, transit=True)
        return True

    def accept_request(self, request: Request, stage: int = 1, *, single_use: bool = False) -> bool:
        if not self.can_accept(single_use):
            return False
        self.state = NeuronState.BUSY
        self.current_request = request
        self.q_stage = stage
        self.remaining_time = request.remaining_service_time
        self.trail_color = request.color
        self.trail_request_id = request.id
        request.attach_to_neuron(self.row, self.col)
        return True

    def finalize_computation(self, single_use: bool = False) -> Optional[Request]:
        req = self.current_request
        self.has_computed = True
        self.processed_requests_count += 1
        self._release_computation(single_use)
        return req

    def release_aborted(self) -> None:
        self._release_computation(False)

    def _release_computation(self, single_use: bool) -> None:
        self.current_request = None
        self.remaining_time = 0
        self.q_stage = 0
        self._update_after_release(single_use)

    def release_transit(self, single_use: bool) -> None:
        self.transit_request = None
        self._update_after_release(single_use)

    def _update_after_release(self, single_use: bool) -> None:
        if self.current_request is not None or self.transit_request is not None:
            return
        if self.pending_fault:
            self.is_operational = False
            self.state = NeuronState.FAULTY
            self.pending_fault = False
        elif self.state != NeuronState.FAULTY:
            self.state = NeuronState.EXHAUSTED if single_use and self.has_computed else NeuronState.FREE

    def record_unprocessed(self) -> None:
        self.unprocessed_requests_count += 1

    def toggle_fault(self) -> Tuple[bool, str]:
        """
        Переключение сбоя с соблюдением принципа неуязвимости нейрона:
        Если нейрон обрабатывает заявку (BUSY), он НЕ сбрасывает ее в отказ,
        а переходит в состояние отложенного сбоя (pending_fault = True).
        Сбой вступит в силу ТОЛЬКО ПОСЛЕ того, как заявка завершит обслуживание
        или покинет систему по причине отказа.
        """
        if self.output_protected:
            return False, "protected"
        if self.row == 0:
            self.input_stream_enabled = not self.input_stream_enabled
            return not self.input_stream_enabled, (
                "input_disabled" if not self.input_stream_enabled else "input_enabled"
            )
        if self.state == NeuronState.FAULTY:
            self.is_operational = True
            self.state = NeuronState.FREE
            self.pending_fault = False
            self.remaining_time = 0
            self.current_request = None
            return False, "restored"
        elif self.state == NeuronState.BUSY:
            self.pending_fault = not self.pending_fault
            return self.pending_fault, ("pending" if self.pending_fault else "cancelled_pending")
        else:
            self.is_operational = False
            self.state = NeuronState.FAULTY
            self.pending_fault = False
            self.remaining_time = 0
            self.current_request = None
            return True, "immediate"

    def get_display_info(self) -> Dict[str, Any]:
        transit = self.transit_request
        return {
            "address": self.address,
            "row": self.row,
            "col": self.col,
            "is_operational": self.is_operational,
            "state": self.state,
            "pending_fault": getattr(self, "pending_fault", False),
            "is_input": self.row == 0,
            "is_output": self.is_output,
            "output_protected": self.output_protected,
            "input_stream_enabled": self.input_stream_enabled,
            "remaining_time": self.remaining_time,
            "ticks_left": self.remaining_time,
            "request_id": self.current_request.id if self.current_request else None,
            "transit_request_id": transit.id if transit else None,
            "transit_color": transit.color if transit else None,
            "transit_remaining_time": transit.remaining_service_time if transit else None,
            "q_required": self.current_request.q_required if self.current_request else None,
            "service_time": self.current_request.service_time if self.current_request else None,
            "request_color": self.current_request.color if self.current_request else None,
            "q_stage": self.q_stage,
            "processed_requests_count": self.processed_requests_count,
            "unprocessed_requests_count": self.unprocessed_requests_count,
            "trail_color": self.trail_color,
            "trail_request_id": self.trail_request_id,
            "has_computed": self.has_computed,
        }


@dataclass
class TickFaults:
    """Независимые отказы до ввода заявок. Состояние входит в историю тактов."""

    probability: float
    seed: int
    sample_size: Optional[int] = None  # None означает все доступные узлы.
    due: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    triggered: List[Tuple[int, int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0 <= self.probability <= 1:
            raise ValueError("Вероятность отказа должна быть от 0 до 1")
        if self.sample_size is not None and self.sample_size < 1:
            raise ValueError("Размер выборки должен быть положительным")

    def schedule(self, address: Tuple[int, int], after: int) -> None:
        if self.sample_size is not None or not self.probability:
            return
        # P(нет отказа за k тактов) = (1-p)**k. Первый успех после
        # восстановления имеет то же распределение, что и при старте.
        delay = 1
        if self.probability < 1:
            u = random.Random(f"{self.seed}:fault:{address}:{after}").random()
            delay += math.floor(math.log1p(-u) / math.log1p(-self.probability))
        self.due.setdefault(after + delay, []).append(address)

    def restore_node(self, address: Tuple[int, int], tick: int) -> None:
        for when, addresses in list(self.due.items()):
            if address in addresses:
                addresses.remove(address)
                if not addresses:
                    del self.due[when]
        self.schedule(address, tick)


@dataclass
class SimulationSnapshot:
    tick: int
    neurons_state: Dict[Tuple[int, int], Dict[str, Any]] | List[List[Dict[str, Any]]]
    requests: List[Request]
    active_count: int
    completed_count: int
    rejected_count: int
    total_generated: int
    new_logs: List[Dict[str, str]]
    next_input_idx: int
    scheduled_faults: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    tick_faults: Optional[TickFaults] = None
    arrival_mode: str = ArrivalMode.DETERMINISTIC.value
    arrival_rate: float = 0.5
    arrival_seed: Optional[int] = None
    generation_ticks: Optional[List[int]] = None
    generation_start_tick: int = 1
    generation_period: int = 2
    poisson_schedule: Dict[int, int] = field(default_factory=dict)
    input_cursor: int = 0
    random_q_enabled: bool = False
    random_q_min: int = 2
    random_q_max: int = 4
    random_q_seed: Optional[int] = None
    random_q_seed_fixed: bool = False
    random_q_values: List[int] = field(default_factory=list)
    return_to_origin: Optional[bool] = None


class BaseArchitecture(abc.ABC):
    """
    Абстрактный суперкласс для топологий НС АЦП.
    Инкапсулирует потактовую симуляцию, историю (Memento), управление сбоями и снапшотами.
    """

    requires_output = False

    def __init__(
        self,
        q_required: int = 4,
        total_initial_requests: int = 4,
        single_use: bool = False,
        return_to_origin: bool = True,
        generation_ticks: Optional[List[int]] = None
    ):
        self.q_required: int = q_required
        self.total_initial_requests: int = total_initial_requests
        self.single_use: bool = single_use
        self.return_to_origin: bool = return_to_origin
        self.generation_ticks: Optional[List[int]] = list(generation_ticks) if generation_ticks is not None else None
        self.generation_start_tick: int = 1
        self.generation_period: int = 2
        self.arrival_mode: str = ArrivalMode.DETERMINISTIC.value
        self.arrival_rate: float = 0.5
        self.arrival_seed: Optional[int] = None
        self.poisson_schedule: Dict[int, int] = {}
        self.record_history: bool = True
        self.compact = False

        self.current_tick: int = 0
        self.total_generated: int = 0
        self.completed_count: int = 0
        self.rejected_count: int = 0
        self.next_input_idx: int = 0
        self.input_cursor: int = 0
        self.random_q_enabled: bool = False
        self.random_q_min: int = 2
        self.random_q_max: int = q_required
        self.random_q_seed: Optional[int] = None
        self.random_q_seed_fixed: bool = False
        self.random_q_values: List[int] = []

        self.all_requests: List[Request] = []
        self.logs: List[Dict[str, str]] = []
        self.history: List[SimulationSnapshot] = []
        self.current_history_index: int = 0
        self.scheduled_faults: Dict[int, List[Tuple[int, int]]] = {}
        self.tick_faults: Optional[TickFaults] = None

        self.neurons_map: Dict[Tuple[int, int], Neuron] = {}

    def set_return_to_origin(self, val: bool) -> None:
        """Переключить приоритет маршрутизации на последующих тактах."""
        mode = bool(val)
        if self.return_to_origin == mode:
            return
        self.truncate_future()
        self.return_to_origin = mode
        mode_str = "приоритет возврата в исходный столбец" if mode else "движение вниз по новому столбцу"
        log_start = len(self.logs)
        self.log_event("SYS", f"Режим маршрутизации: {mode_str}.")
        self._update_current_snapshot(self.logs[log_start:])

    def set_generation_ticks(self, ticks: Optional[List[int]]) -> None:
        """Установка детерминированного расписания заявок.

        При ``None`` сохраняется прежний режим генерации по нечётным тактам.
        Изменение расписания начинает новую ветку истории, чтобы уже
        записанные снимки не смешивались с новым сценарием.
        """
        self.truncate_future()
        self.arrival_mode = ArrivalMode.DETERMINISTIC.value
        self.poisson_schedule = {}
        self.generation_ticks = (
            sorted({int(tick) for tick in ticks if int(tick) >= 1})
            if ticks is not None
            else None
        )
        if ticks is None:
            self.generation_start_tick = 1
            self.generation_period = 2
        self.arrival_seed = None
        ticks_str = f"такты {self.generation_ticks}" if self.generation_ticks is not None else "нечетные такты"
        log_start = len(self.logs)
        self.log_event("SYS", f"Расписание генерации заявок: {ticks_str}.")
        if self.history:
            self._update_current_snapshot(self.logs[log_start:])

    def set_periodic_generation(self, start_tick: int, period: int) -> None:
        """Настроить первый такт и период поступления заявок без сброса симуляции."""
        start_tick = int(start_tick)
        period = int(period)
        if start_tick < 1 or period < 1:
            raise ValueError("Первый такт и период должны быть положительными")

        self.truncate_future()
        log_start = len(self.logs)
        self.arrival_mode = ArrivalMode.DETERMINISTIC.value
        self.arrival_seed = None
        self.poisson_schedule = {}
        self.generation_ticks = None
        self.generation_start_tick = start_tick
        self.generation_period = period
        self.log_event("SYS", f"Появление заявок: первый такт {start_tick}, период {period}.")
        if self.history:
            self._update_current_snapshot(self.logs[log_start:])

    def set_arrival_process(
        self,
        mode: str | ArrivalMode = ArrivalMode.DETERMINISTIC,
        rate: float = 0.5,
        seed: Optional[int] = None,
        generation_ticks: Optional[List[int]] = None,
    ) -> None:
        """Настроить детерминированный или пуассоновский поток заявок.

        Для пуассоновского режима расписание строится заранее по seed. Это
        делает результаты воспроизводимыми и сохраняет одинаковую генерацию
        при перемотке Memento-истории.
        """
        normalized = mode.value if isinstance(mode, ArrivalMode) else str(mode).strip().lower()
        aliases = {
            "deterministic": ArrivalMode.DETERMINISTIC.value,
            "fixed": ArrivalMode.DETERMINISTIC.value,
            "по расписанию": ArrivalMode.DETERMINISTIC.value,
            "poisson": ArrivalMode.POISSON.value,
            "пуассоновский": ArrivalMode.POISSON.value,
        }
        normalized = aliases.get(normalized, normalized)
        if normalized not in {item.value for item in ArrivalMode}:
            raise ValueError(f"Неизвестный режим генерации заявок: {mode}")

        self.truncate_future()
        log_start = len(self.logs)
        self.arrival_mode = normalized
        self.arrival_seed = seed
        if generation_ticks is not None:
            self.generation_ticks = sorted({int(tick) for tick in generation_ticks if int(tick) >= 1})

        if normalized == ArrivalMode.POISSON.value:
            generator = PoissonRequestGenerator(float(rate), seed=seed)
            self.arrival_rate = float(rate)
            self.poisson_schedule = generator.schedule(self.total_initial_requests)
            scheduled_ticks = sorted(self.poisson_schedule)
            preview = scheduled_ticks[:8]
            preview_text = ", ".join(map(str, preview))
            if len(scheduled_ticks) > len(preview):
                preview_text += ", …"
            self.log_event(
                "SYS",
                f"Пуассоновский поток заявок: λ={self.arrival_rate:g}, seed={seed if seed is not None else 'random'}, "
                f"заявок {self.total_initial_requests}, тактов с приходом {len(scheduled_ticks)} "
                f"(первые: {preview_text or 'нет'}).",
            )
        else:
            self.arrival_rate = float(rate)
            self.poisson_schedule = {}
            ticks_str = (
                f"такты {self.generation_ticks}" if self.generation_ticks is not None
                else f"первый такт {self.generation_start_tick}, период {self.generation_period}"
            )
            self.log_event("SYS", f"Детерминированный поток заявок: {ticks_str}.")

        if self.history:
            self._update_current_snapshot(self.logs[log_start:])

    def get_arrival_config(self) -> Dict[str, Any]:
        """Вернуть сериализуемую конфигурацию генератора заявок."""
        return {
            "mode": self.arrival_mode,
            "rate": self.arrival_rate,
            "seed": self.arrival_seed,
            "generation_ticks": list(self.generation_ticks) if self.generation_ticks is not None else None,
            "generation_start_tick": self.generation_start_tick,
            "generation_period": self.generation_period,
            "schedule": dict(self.poisson_schedule),
        }

    def set_random_q(
        self,
        enabled: bool,
        min_q: int = 2,
        max_q: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        """Выбирать разрядность отдельно для каждой заявки в заданных границах.

        Последовательность создаётся один раз и сохраняется в истории, чтобы
        перемотка и ветвление не меняли уже выбранные значения.
        """
        upper = self.q_required if max_q is None else int(max_q)
        lower = int(min_q)
        if lower < 1 or upper < lower:
            raise ValueError("Некорректный диапазон случайной разрядности")
        self.truncate_future()
        log_start = len(self.logs)
        self.random_q_enabled = bool(enabled)
        self.random_q_seed_fixed = self.random_q_enabled and seed is not None
        self.random_q_min = lower
        self.random_q_max = upper
        if self.random_q_enabled:
            self.random_q_seed = seed if seed is not None else random.SystemRandom().randrange(2**63)
            rng = random.Random(self.random_q_seed)
            self.random_q_values = ([] if self.compact and getattr(self, "formulas", None)
                                    else [rng.randint(lower, upper) for _ in range(self.total_initial_requests)])
            self.log_event("SYS", "Для каждой заявки выбирается своя разрядность.")
        else:
            self.random_q_seed = None
            self.random_q_values = []
            self.log_event("SYS", f"Постоянная разрядность заявок: q={self.q_required}.")
        if self.history:
            self._update_current_snapshot(self.logs[log_start:])

    def set_history_enabled(self, enabled: bool) -> None:
        """Отключить дорогие снимки для headless/batch-прогонов.

        Начальный снимок сохраняется, поэтому обычная машина времени остаётся
        совместимой, а пакетные эксперименты не расходуют память на копию всей
        истории после каждого такта.
        """
        self.record_history = bool(enabled)

    @property
    def input_columns_count(self) -> int:
        """Количество входных узлов на слое 0."""
        inputs = [addr[1] for addr in self.neurons_map if addr[0] == 0]
        return max(1, len(inputs))

    @abc.abstractmethod
    def reset_topology(self) -> None:
        """Построение/сброс узлов топологии и заполнение self.neurons_map."""
        pass

    @abc.abstractmethod
    def get_candidate_neighbors(self, neuron: Neuron, request: Request) -> List[Tuple[Neuron, str]]:
        """Локальный поиск смежных физических линий связи без опроса соседей."""
        pass

    @abc.abstractmethod
    def get_topology_info(self) -> Dict[str, Any]:
        """Возвращает метаданные для визуализации графа (узлы, координаты, ребра)."""
        pass

    def get_neuron(self, address: Any) -> Optional[Neuron]:
        if isinstance(address, (tuple, list)) and len(address) == 2:
            return self.neurons_map.get((address[0], address[1]))
        return self.neurons_map.get(address)

    def all_neurons(self) -> List[Neuron]:
        return list(self.neurons_map.values())

    def is_finished(self) -> bool:
        if self.next_input_idx < self.total_initial_requests:
            enabled = any(n.row == 0 and n.input_stream_enabled for n in self.all_neurons())
            if self.arrival_mode == ArrivalMode.POISSON.value:
                future_arrivals = any(tick > self.current_tick for tick in self.poisson_schedule)
            elif self.generation_ticks is not None:
                future_arrivals = any(tick > self.current_tick for tick in self.generation_ticks)
            else:
                future_arrivals = True
            if enabled and future_arrivals:
                return False
        return self.current_tick > 0 and all(r.is_finished() for r in self.all_requests)

    def _arrivals_due(self, tick: int) -> int:
        if self.arrival_mode == ArrivalMode.POISSON.value:
            return self.poisson_schedule.get(tick, 0)
        if self.generation_ticks is not None:
            return int(tick in self.generation_ticks)
        return int(tick >= self.generation_start_tick and
                   (tick - self.generation_start_tick) % self.generation_period == 0)

    def inject_initial_requests(self, tick: int) -> List[Request]:
        if self.next_input_idx >= self.total_initial_requests:
            return []
        requested_count = self._arrivals_due(tick)
        if not requested_count:
            return []

        input_neurons = sorted((n for n in self.all_neurons() if n.row == 0), key=lambda n: n.col)
        if not input_neurons or not any(n.input_stream_enabled for n in input_neurons):
            return []

        requests: List[Request] = []
        for _ in range(min(requested_count, self.total_initial_requests - self.next_input_idx)):
            for _ in range(len(input_neurons)):
                index = self.input_cursor % len(input_neurons)
                self.input_cursor = (index + 1) % len(input_neurons)
                entry = input_neurons[index]
                if entry.input_stream_enabled:
                    break
            requests.append(self._new_request(entry, tick))
        return requests

    def _new_request(self, entry: Optional[Neuron], tick: int) -> Request:
        index = self.next_input_idx
        required_q = (
            self.random_q_values[index]
            if self.random_q_enabled and index < len(self.random_q_values)
            else self.q_required
        )
        self.next_input_idx += 1
        return Request(index + 1, required_q, entry.address if entry else None, tick)

    def log_event(self, event_type: str, message: str) -> None:
        if self.compact and event_type not in {"FAULT", "INPUT_DISABLED"}:
            return
        self.logs.append({
            "tick": self.current_tick,
            "type": event_type,
            "msg": message
        })

    def truncate_future(self) -> None:
        if self.current_history_index < len(self.history) - 1:
            self.history = self.history[:self.current_history_index + 1]
            self.logs = [entry for entry in self.logs if entry["tick"] <= self.current_tick]

    def _record_snapshot(self, new_logs: List[Dict[str, str]]) -> None:
        if not self.record_history and self.history:
            return
        self.history.append(self._make_snapshot(new_logs))
        self.current_history_index = len(self.history) - 1

    def _update_current_snapshot(self, new_logs: Optional[List[Dict[str, str]]] = None) -> None:
        index = self.current_history_index
        if self.history and index < len(self.history):
            logs = self.history[index].new_logs + (new_logs or [])
            self.history[index] = self._make_snapshot(logs)

    def _make_snapshot(self, new_logs: List[Dict[str, str]]) -> SimulationSnapshot:
        return SimulationSnapshot(
            tick=self.current_tick,
            neurons_state={neuron.address: neuron.get_display_info() for neuron in self.all_neurons()},
            requests=copy.deepcopy(self.all_requests),
            active_count=sum(req.status == RequestStatus.IN_PROGRESS for req in self.all_requests),
            completed_count=self.completed_count,
            rejected_count=self.rejected_count,
            total_generated=self.total_generated,
            new_logs=list(new_logs),
            next_input_idx=self.next_input_idx,
            scheduled_faults=copy.deepcopy(self.scheduled_faults),
            tick_faults=copy.deepcopy(self.tick_faults),
            arrival_mode=self.arrival_mode,
            arrival_rate=self.arrival_rate,
            arrival_seed=self.arrival_seed,
            generation_ticks=list(self.generation_ticks) if self.generation_ticks is not None else None,
            generation_start_tick=self.generation_start_tick,
            generation_period=self.generation_period,
            poisson_schedule=dict(self.poisson_schedule),
            input_cursor=self.input_cursor,
            random_q_enabled=self.random_q_enabled,
            random_q_min=self.random_q_min,
            random_q_max=self.random_q_max,
            random_q_seed=self.random_q_seed,
            random_q_seed_fixed=self.random_q_seed_fixed,
            random_q_values=list(self.random_q_values),
            return_to_origin=self.return_to_origin,
        )

    def _restore_from_snapshot(self, s: SimulationSnapshot) -> None:
        self.current_tick = s.tick
        self.total_generated = s.total_generated
        self.completed_count = s.completed_count
        self.rejected_count = s.rejected_count
        self.next_input_idx = s.next_input_idx
        self.scheduled_faults = copy.deepcopy(getattr(s, "scheduled_faults", {}))
        self.tick_faults = copy.deepcopy(s.tick_faults)
        self.all_requests = copy.deepcopy(s.requests)
        self.arrival_mode = getattr(s, "arrival_mode", self.arrival_mode)
        self.arrival_rate = getattr(s, "arrival_rate", self.arrival_rate)
        self.arrival_seed = getattr(s, "arrival_seed", self.arrival_seed)
        ticks = getattr(s, "generation_ticks", self.generation_ticks)
        self.generation_ticks = list(ticks) if ticks is not None else None
        self.generation_start_tick = getattr(s, "generation_start_tick", 1)
        self.generation_period = getattr(s, "generation_period", 2)
        self.poisson_schedule = dict(getattr(s, "poisson_schedule", self.poisson_schedule))
        self.input_cursor = getattr(s, "input_cursor", 0)
        self.random_q_enabled = getattr(s, "random_q_enabled", False)
        self.random_q_min = getattr(s, "random_q_min", 2)
        self.random_q_max = getattr(s, "random_q_max", self.q_required)
        self.random_q_seed = getattr(s, "random_q_seed", None)
        self.random_q_seed_fixed = getattr(s, "random_q_seed_fixed", False)
        self.random_q_values = list(getattr(s, "random_q_values", []))
        if s.return_to_origin is not None:
            self.return_to_origin = s.return_to_origin

        requests_by_id = {request.id: request for request in self.all_requests}
        is_dict = isinstance(s.neurons_state, dict)
        for n in self.all_neurons():
            if is_dict:
                info = s.neurons_state.get(n.address)
            else:
                r, c = n.address
                if r < len(s.neurons_state) and c < len(s.neurons_state[r]):
                    info = s.neurons_state[r][c]
                else:
                    info = None
            if info:
                n.is_operational = info.get("is_operational", True)
                n.pending_fault = info.get("pending_fault", False)
                n.input_stream_enabled = info.get("input_stream_enabled", True)
                n.state = info["state"]
                n.remaining_time = info.get("remaining_time", 0)
                n.q_stage = info.get("q_stage", 0)
                n.processed_requests_count = info.get("processed_requests_count", 0)
                n.unprocessed_requests_count = info.get("unprocessed_requests_count", 0)
                n.trail_color = info.get("trail_color")
                n.trail_request_id = info.get("trail_request_id")
                n.has_computed = info.get("has_computed", False)
                n.current_request = requests_by_id.get(info.get("request_id"))
                n.transit_request = requests_by_id.get(info.get("transit_request_id"))

    def toggle_neuron_fault(self, row: int, col: int) -> bool:
        neuron = self.get_neuron((row, col))
        if neuron is None or neuron.output_protected:
            return False
        self.truncate_future()
        log_start = len(self.logs)
        is_fault_active, status = neuron.toggle_fault()
        if self.tick_faults and status in ("restored", "cancelled_pending"):
            self.tick_faults.restore_node(neuron.address, self.current_tick)

        if status == "input_disabled":
            self.log_event("INPUT_DISABLED", f"У входного нейрона {neuron.address} отключён входной поток.")
        elif status == "input_enabled":
            self.log_event("INPUT_ENABLED", f"У входного нейрона {neuron.address} включён входной поток.")
        elif status == "restored":
            self.log_event("SYS", f"Нейрон {neuron.address} восстановлен и снова исправен.")
        elif status == "pending":
            self.log_event(
                "FAULT",
                f"Неисправность узла {neuron.address} отложена: в работе {neuron.active_request_ids()}. "
                "Неисправность вступит в силу после освобождения узла."
            )
        elif status == "cancelled_pending":
            self.log_event("SYS", f"Отложенная неисправность узла {neuron.address} отменена.")
        elif status == "immediate":
            self.log_event("FAULT", f"Нейрон {neuron.address} переведен в неисправное состояние.")

        if self.history:
            self._update_current_snapshot(self.logs[log_start:])
        return is_fault_active

    def randomize_faults(self, count: int = 1, probability: float = 1.0, seed: Optional[int] = None) -> List[Tuple[int, int]]:
        """Inject random faults; busy neurons receive a deferred pending_fault."""
        selected = self._select_fault_targets(count, probability, random.Random(seed))
        if not selected:
            return []
        self.truncate_future()
        log_start = len(self.logs)
        changed: List[Tuple[int, int]] = []
        for neuron in selected:
            active, status = neuron.toggle_fault()
            if status == "pending":
                self.log_event("FAULT", f"Неисправность нейрона {neuron.address} отложена до его освобождения.")
            elif active:
                self.log_event("FAULT", f"Случайная неисправность: нейрон {neuron.address} переведен в неисправное состояние.")
            if status != "cancelled_pending":
                changed.append(neuron.address)
        if changed:
            self._update_current_snapshot(self.logs[log_start:])
        return changed

    def _fault_candidates(self, *, exclude_scheduled: bool = False) -> List[Neuron]:
        scheduled = {
            address for addresses in self.scheduled_faults.values() for address in addresses
        } if exclude_scheduled else set()
        return [
            neuron for neuron in self.all_neurons()
            if neuron.row != 0 and not neuron.output_protected and neuron.is_operational and not neuron.pending_fault
            and neuron.address not in scheduled
        ]

    def fault_candidate_count(self, *, exclude_scheduled: bool = False) -> int:
        return len(self._fault_candidates(exclude_scheduled=exclude_scheduled))

    def set_tick_faults(self, probability: Optional[float], *, seed: int = 0,
                        sample_size: Optional[int] = None) -> None:
        """None выключает процесс. Новые правила действуют со следующего такта."""
        process = None if probability is None else TickFaults(probability, seed, sample_size)
        if process and sample_size is None:
            for neuron in self._fault_candidates():
                process.schedule(neuron.address, self.current_tick)
        self.truncate_future()
        self.tick_faults = process
        log_start = len(self.logs)
        self.log_event("SYS", "Потактовые отказы выключены." if process is None else
                       f"Отказы на каждом такте: p={probability:g}, узлов {sample_size or 'все'}, seed={seed}.")
        self._update_current_snapshot(self.logs[log_start:])

    def _apply_tick_faults(self) -> None:
        process = self.tick_faults
        if process is None or process.probability == 0:
            return
        if process.sample_size is None:
            addresses = process.due.pop(self.current_tick, ())
        else:
            rng = random.Random(f"{process.seed}:sample:{self.current_tick}")
            pool = self._fault_candidates()
            sample = rng.sample(pool, min(len(pool), process.sample_size))
            addresses = [n.address for n in sample if rng.random() < process.probability]
        for address in addresses:
            neuron = self.neurons_map[address]
            if not neuron.is_operational or neuron.pending_fault:
                continue
            _, status = neuron.toggle_fault()
            process.triggered.append((self.current_tick, *address))
            result = "отложен до освобождения" if status == "pending" else "активирован"
            self.log_event("FAULT", f"Потактовый отказ нейрона {address} {result}.")

    def _select_fault_targets(
        self, count: int, probability: float, rng: random.Random, *, exclude_scheduled: bool = False,
    ) -> List[Neuron]:
        if count <= 0 or probability <= 0:
            return []
        candidates = self._fault_candidates(exclude_scheduled=exclude_scheduled)
        rng.shuffle(candidates)
        return [neuron for neuron in candidates[:count] if rng.random() < probability]

    def schedule_random_faults(
        self,
        count: int = 1,
        probability: float = 1.0,
        seed: Optional[int] = None,
    ) -> Dict[int, List[Tuple[int, int]]]:
        """Schedule random faults to appear during future simulation ticks.

        The selected neurons are not disabled immediately.  At their scheduled
        tick the normal ``pending_fault`` rule is used, so a busy neuron first
        finishes its current request and only then becomes faulty.
        """
        rng = random.Random(seed)
        selected = self._select_fault_targets(count, probability, rng, exclude_scheduled=True)
        if not selected:
            return {}

        self.truncate_future()
        horizon = max(
            self.current_tick + 4,
            self.current_tick + (3 * self.q_required + 2),
            self.current_tick + (2 * max(1, self.total_initial_requests)),
        )
        future_ticks = list(range(self.current_tick + 1, horizon + 1))
        rng.shuffle(future_ticks)
        plan: Dict[int, List[Tuple[int, int]]] = {}
        for index, neuron in enumerate(selected):
            tick = future_ticks[index % len(future_ticks)]
            plan.setdefault(tick, []).append(neuron.address)
        for tick, addresses in plan.items():
            self.scheduled_faults.setdefault(tick, []).extend(addresses)
        log_start = len(self.logs)
        total = sum(len(addresses) for addresses in plan.values())
        self.log_event(
            "FAULT_PLAN",
            f"Запланировано случайных отказов: {total}; такты {sorted(plan)}; seed={seed if seed is not None else 'random'}.",
        )
        if self.history:
            self._update_current_snapshot(self.logs[log_start:])
        return plan

    def _apply_scheduled_faults(self, tick: int) -> None:
        addresses = self.scheduled_faults.pop(tick, [])
        for address in addresses:
            neuron = self.get_neuron(address)
            if neuron is not None and (neuron.row == 0 or neuron.output_protected):
                self.log_event("SYS", f"Плановая неисправность {address} пропущена: нейрон защищён.")
                continue
            if neuron is None or not neuron.is_operational or neuron.pending_fault:
                self.log_event("FAULT_SKIP", f"Плановый отказ {address} пропущен: узел недоступен или уже ожидает отказа.")
                continue
            active, status = neuron.toggle_fault()
            if status == "pending":
                self.log_event(
                    "FAULT",
                    f"Плановый случайный отказ {address} отложен до освобождения узла ({neuron.active_request_ids()}).",
                )
            elif active:
                self.log_event("FAULT", f"Плановая неисправность: нейрон {address} переведен в неисправное состояние.")

    def step_simulation(self) -> None:
        if self.is_finished():
            return

        self.current_tick += 1
        cycle_logs_start = len(self.logs)

        # Apply scheduled failures before routing.  Busy neurons receive a
        # deferred fault and therefore finish their current request normally.
        self._apply_scheduled_faults(self.current_tick)
        self._apply_tick_faults()

        # 1. Ввод новых заявок
        new_injected = self.inject_initial_requests(self.current_tick)
        for req in new_injected:
            self.total_generated += 1
            self.all_requests.append(req)
            entry = self.get_neuron(req.input_neuron_index)
            if entry and entry.accept_request(req, stage=1):
                self.log_event(
                    "INPUT",
                    f"Заявка #{req.id} (q={req.q_required}, T={req.service_time}) вошла в {entry.address}. Осталось занять: {req.q_remaining}."
                )
            else:
                if entry:
                    entry.record_unprocessed()
                reason = (
                    "Нет доступного входа в такт поступления" if req.input_neuron_index is None
                    else f"Вход {req.input_neuron_index} недоступен"
                )
                req.mark_rejected(self.current_tick, reason)
                self.rejected_count += 1
                self.log_event("REJECT", f"Заявка #{req.id} отклонена. {reason}.")

        # 2. Продвижение конвейера (для заявок с q_remaining > 0, исключая только что вошедшие)
        active_pipeline_reqs = [
            r for r in self.all_requests
            if r.status == RequestStatus.IN_PROGRESS and self._needs_route_step(r) and r not in new_injected
        ]
        for req in active_pipeline_reqs:
            last_pos = req.path[-1]
            last_neuron = self.get_neuron(last_pos)
            if not last_neuron:
                continue

            candidates = self.get_candidate_neighbors(last_neuron, req)
            step = self._try_route(req, candidates)
            if step is None:
                if self._can_wait_for_route(req, candidates):
                    req.waiting_ticks += 1
                else:
                    self._reject_at_neuron(req, last_neuron)
                continue
            target, direction = step
            transit = target.transit_request is req
            self.log_event(
                "TRANSIT" if transit else "ROUTE",
                f"Заявка #{req.id}: {last_neuron.address} -> {target.address} ({direction}). "
                f"Осталось занять: {req.q_remaining}."
            )
            if not self._needs_route_step(req):
                self._on_route_built(req, target)

        # 3. Такт поступления и ожидание свободного узла входят в срок жизни.
        for req in self.all_requests:
            if req.status == RequestStatus.IN_PROGRESS:
                self._process_request_tick(req)

        new_logs = self.logs[cycle_logs_start:]
        self._record_snapshot(new_logs)

    def _try_route(self, request: Request, candidates: List[Tuple[Neuron, str]]) -> Optional[Tuple[Neuron, str]]:
        stage = request.q_required - request.q_remaining + 1 if request.q_remaining else 0
        for target, direction in candidates:
            if target.accept_request(request, stage, single_use=self.single_use):
                return target, direction
        return None

    def _needs_route_step(self, request: Request) -> bool:
        return request.q_remaining > 0

    def _on_route_built(self, request: Request, last_neuron: Neuron) -> None:
        if self.compact:
            return
        self.log_event("BUILT", f"Заявка #{request.id}: цепочка ОИН построена. {request.get_path_string()}")

    def _can_wait_for_route(self, request: Request, candidates: List[Tuple[Neuron, str]]) -> bool:
        return False

    def _reject_at_neuron(self, request: Request, neuron: Neuron, reason: str = "") -> None:
        reason = reason or "Все кандидаты на следующем слое недоступны"
        request.mark_rejected(self.current_tick, reason)
        self.rejected_count += 1
        self.log_event("REJECT", f"Заявка #{request.id} отклонена в {neuron.address}. {reason}.")
        self._release_route(request)

    def _process_request_tick(self, request: Request) -> None:
        request.remaining_service_time -= 1
        if not self.compact:
            for address in request.path:
                neuron = self.get_neuron(address)
                if neuron is not None and neuron.current_request is request:
                    neuron.remaining_time = request.remaining_service_time

        if request.remaining_service_time == 0:
            if self._needs_route_step(request):
                last = self.get_neuron(request.path[-1])
                self._reject_at_neuron(request, last, "Время жизни истекло до достижения выхода")
            else:
                self._complete_request(request)

    def _complete_request(self, request: Request) -> None:
        request.mark_completed(self.current_tick)
        self.completed_count += 1
        if not self.compact:
            duration = self.current_tick - request.created_at_tick + 1
            self.log_event(
                "DONE",
                f"Заявка #{request.id} (q={request.q_required}) завершена за {duration} т., "
                f"из них в ожидании {request.waiting_ticks} т. Путь: {request.get_path_string()}",
            )
        self._release_route(request)

    def _release_route(self, request: Request) -> None:
        for address in request.path:
            neuron = self.get_neuron(address)
            if neuron is None:
                continue
            was_pending = neuron.pending_fault
            if neuron.transit_request is request:
                neuron.release_transit(self.single_use)
            elif neuron.current_request is request:
                if request.status == RequestStatus.COMPLETED:
                    neuron.finalize_computation(self.single_use)
                else:
                    neuron.record_unprocessed()
                    neuron.release_aborted()
            if was_pending and not neuron.is_operational:
                self.log_event("FAULT", f"Нейрон {address} переведен в неисправное состояние после освобождения.")

    def step_forward(self) -> None:
        if self.current_history_index < len(self.history) - 1:
            self.current_history_index += 1
            self._restore_from_snapshot(self.history[self.current_history_index])
        else:
            self.step_simulation()

    def step_backward(self) -> None:
        if self.current_history_index > 0:
            self.current_history_index -= 1
            self._restore_from_snapshot(self.history[self.current_history_index])

    def fast_forward_to_end(self, max_ticks: int = 500, *, on_new_tick: Optional[Callable[[], None]] = None) -> None:
        while not self.is_finished() and max_ticks > 0:
            is_new_tick = self.current_history_index >= len(self.history) - 1
            self.step_forward()
            if on_new_tick is not None and is_new_tick:
                on_new_tick()
            max_ticks -= 1

    def go_to_history_tick(self, idx: int) -> None:
        if 0 <= idx < len(self.history):
            self.current_history_index = idx
            self._restore_from_snapshot(self.history[idx])

    def reset(self) -> None:
        self.current_tick = 0
        self.total_generated = 0
        self.completed_count = 0
        self.rejected_count = 0
        self.next_input_idx = 0
        self.input_cursor = 0
        self.all_requests.clear()
        self.logs.clear()
        self.history.clear()
        self.scheduled_faults.clear()
        process = self.tick_faults
        self.tick_faults = None
        self.reset_topology()
        if self.random_q_enabled and not self.random_q_seed_fixed:
            self.set_random_q(True, self.random_q_min, self.random_q_max)
        if process:
            self.set_tick_faults(process.probability, seed=process.seed, sample_size=process.sample_size)
        self._record_snapshot([])
        self.log_event("SYS", "Сброс архитектуры к начальному состоянию.")


def __getattr__(name: str) -> Any:
    """Сохранить старые импорты контроллера и топологий без циклических зависимостей."""
    if name in {"ToroidalGridArchitecture", "Matrix16Architecture", "PyramidalArchitecture",
                "RhomboidArchitecture", "ShapedArchitecture", "SimulationEngine", "shaped_widths"}:
        import topologies
        return getattr(topologies, name)
    if name == "SimulationController":
        from controller import SimulationController
        return SimulationController
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
