"""Три топологии симулятора и общая геометрия послойных связей."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from formulas import FormulaSettings
from models import ArrivalMode, BaseArchitecture, Neuron, NeuronState, Request


def vulnerable_count(widths: list[int], *, protect_outputs: bool) -> int:
    """Число нейронов, подверженных отказам, до любых стартовых неисправностей."""
    return sum(widths[1:-1] if protect_outputs else widths[1:])


class ToroidalGridArchitecture(BaseArchitecture):
    """
    Тороидальная матричная архитектура 6x6.
    Закольцована только по горизонтали (по вертикали закольцовывание отсутствует).
    Поддерживает переключение между режимами:
    - return_to_origin=True: нейрон возвращается в свою ячейку (маятниковый возврат к исходному каналу).
    - return_to_origin=False: нейрон не возвращается (идет вниз при смещении).
    """

    _EDGE_TYPES = ("primary", "lateral", "lateral")

    def __init__(
        self,
        rows: int = 6,
        cols: int = 6,
        q_required: int = 4,
        total_initial_requests: int = 6,
        single_use: bool = False,
        return_to_origin: bool = True,
        generation_ticks: Optional[List[int]] = None
    ):
        super().__init__(
            q_required=q_required,
            total_initial_requests=total_initial_requests,
            single_use=single_use,
            return_to_origin=return_to_origin,
            generation_ticks=generation_ticks
        )
        self.rows: int = rows
        self.cols: int = cols
        self.neurons: List[List[Neuron]] = []
        self.reset_topology()
        self._record_snapshot([])
        self.log_event("SYS", f"Инициализация тора {rows}x{cols}: {total_initial_requests} заявок, q={q_required}, return_to_origin={return_to_origin}.")

    @property
    def input_columns_count(self) -> int:
        return self.cols

    def reset_topology(self) -> None:
        self.neurons = [
            [Neuron(r, c) for c in range(self.cols)]
            for r in range(self.rows)
        ]
        self.neurons_map = {n.address: n for row in self.neurons for n in row}
        self.next_input_idx = 0

    def get_candidate_neighbors(self, neuron: Neuron, request: Request) -> List[Tuple[Neuron, str]]:
        if neuron.row >= self.rows - 1:
            return []
        next_row = neuron.row + 1
        cur_col = neuron.col
        orig_col = request.origin_col

        col_center = cur_col
        col_left = (cur_col - 1) % self.cols
        col_right = (cur_col + 1) % self.cols

        n_center = self.neurons[next_row][col_center]
        n_left = self.neurons[next_row][col_left]
        n_right = self.neurons[next_row][col_right]

        if cur_col == orig_col or not self.return_to_origin:
            return [
                (n_center, "центр (прямо вниз)"),
                (n_left, "лево"),
                (n_right, "право")
            ]

        # Режим с возвратом в исходную ячейку (маятниковый возврат к исходному каналу)
        dist_left = (cur_col - orig_col) % self.cols
        dist_right = (orig_col - cur_col) % self.cols

        if dist_left < dist_right:
            return [
                (n_left, "возврат к каналу (влево)"),
                (n_center, "продолжение смещения (центр)"),
                (n_right, "маневр вправо")
            ]
        else:
            return [
                (n_right, "возврат к каналу (вправо)"),
                (n_center, "продолжение смещения (центр)"),
                (n_left, "маневр влево")
            ]

    def _connection_targets(self, col: int) -> List[Tuple[int, str]]:
        return [(col, "прямо вниз"), (col - 1, "влево"), (col + 1, "вправо")]

    def get_topology_info(self) -> Dict[str, Any]:
        nodes = []
        for r in range(self.rows):
            for c in range(self.cols):
                nodes.append({
                    "address": (r, c),
                    "label": f"[{r}, {c}]",
                    "row": r,
                    "col": c,
                    "x": (c + 0.5) / self.cols,
                    "y": (r + 0.5) / self.rows,
                    "is_input": (r == 0)
                })

        edges = []
        for r in range(self.rows - 1):
            next_r = r + 1
            for c in range(self.cols):
                for priority, (target_col, _) in enumerate(self._connection_targets(c), start=1):
                    edges.append({
                        "from": (r, c), "to": (next_r, target_col % self.cols),
                        "priority": priority, "type": self._EDGE_TYPES[priority - 1],
                        "color": "#00bcd4" if priority == 1 else "#546e7a",
                        "wrap": self.cols > 2 and not 0 <= target_col < self.cols,
                    })

        return {
            "type": "toroidal_grid",
            "name": f"Тороидальная матрица {self.rows}x{self.cols}",
            "rows": self.rows,
            "cols": self.cols,
            "nodes": nodes,
            "edges": edges,
            "wrap_horizontal": True
        }


class Matrix16Architecture(ToroidalGridArchitecture):
    """Конвейер из 12–16 слоёв по 8 нейронов с защищённым выходом."""

    MIN_ROWS = 12
    ROWS = 16
    COLS = 8
    DEFAULT_REQUESTS_PER_INPUT = 2
    DEFAULT_CONNECTION_COUNT = 3
    _EDGE_TYPES = ("primary", "secondary", "tertiary", "fallback")
    requires_output = True
    has_output_neurons = True
    protect_outputs = True

    def __init__(
        self, q_required: int = 4, total_initial_requests: Optional[int] = None,
        connection_count: int = DEFAULT_CONNECTION_COUNT,
        return_to_origin: bool = False,
        input_request_limits: Optional[List[int]] = None,
        *,
        rows: int = ROWS,
        transit_enabled: bool = False,
        input_precisions: Optional[List[Optional[int]]] = None,
        input_periods: Optional[List[Optional[int]]] = None,
        formulas: Optional[FormulaSettings] = None,
        _widths: Optional[List[int]] = None,
    ):
        if _widths is None and not self.MIN_ROWS <= rows <= self.ROWS:
            raise ValueError("Число слоёв матрицы должно быть от 12 до 16")
        if not 1 <= q_required <= rows:
            raise ValueError("Разрядность не должна превышать число слоёв")
        if connection_count not in (2, 3, 4):
            raise ValueError("Для матрицы можно выбрать от двух до четырёх связей")
        self.widths = list(_widths) if _widths is not None else [self.COLS] * rows
        inputs = self.widths[0]
        if input_request_limits is None:
            limit = self.DEFAULT_REQUESTS_PER_INPUT if total_initial_requests is None else total_initial_requests
            input_request_limits = [limit] * inputs
        if len(input_request_limits) != inputs or any(limit < 0 for limit in input_request_limits):
            raise ValueError("Требуется неотрицательный лимит для каждого входа")
        self.input_request_limits = tuple(input_request_limits)
        if total_initial_requests is None:
            total_initial_requests = sum(self.input_request_limits)
        self.input_precisions = tuple(input_precisions if input_precisions is not None else [None] * inputs)
        self.input_periods = tuple(input_periods if input_periods is not None else [None] * inputs)
        if len(self.input_precisions) != inputs or any(
            q is not None and not 1 <= q <= rows for q in self.input_precisions
        ):
            raise ValueError("Разрядность каждого входа должна быть в пределах числа слоёв")
        if len(self.input_periods) != inputs or any(period is not None and period < 1 for period in self.input_periods):
            raise ValueError("Период каждого входа должен быть положительным")
        self.connection_count = connection_count
        self.transit_enabled = transit_enabled
        self.formulas = formulas
        super().__init__(
            rows=rows, cols=max(self.widths), q_required=q_required,
            total_initial_requests=total_initial_requests, return_to_origin=return_to_origin,
        )
        self.generation_period = self.default_input_period(rows)
        self._update_current_snapshot()

    @staticmethod
    def request_duration(q: int, layers: int) -> int:
        return 2 * q + layers + 2

    @staticmethod
    def default_input_period(layers: int) -> int:
        return 3 * layers + 3

    def reset_topology(self) -> None:
        self.neurons = [
            [Neuron(row, col, is_output=row == self.rows - 1, protect_output=self.protect_outputs)
             for col in range(width)]
            for row, width in enumerate(self.widths)
        ]
        self.neurons_map = {neuron.address: neuron for layer in self.neurons for neuron in layer}
        self.next_input_idx = 0
        self._input_counts = [0] * self.input_columns_count
        self._last_by_input: List[Optional[Request]] = [None] * self.input_columns_count

    def _track_input(self, request: Request) -> None:
        col = request.origin_col
        if col is not None:
            self._input_counts[col] += 1
            self._last_by_input[col] = request

    def _restore_from_snapshot(self, snapshot) -> None:
        super()._restore_from_snapshot(snapshot)
        self._input_counts = [0] * self.input_columns_count
        self._last_by_input = [None] * self.input_columns_count
        for request in self.all_requests:
            self._track_input(request)

    @property
    def input_columns_count(self) -> int:
        return self.widths[0]

    @property
    def planned_requests(self) -> int:
        """Квоты работающих входов плюс уже принятые заявки отключённых."""
        disabled = {n.col for n in self.neurons[0] if not n.input_stream_enabled}
        count = sum(limit for col, limit in enumerate(self.input_request_limits) if col not in disabled)
        if disabled:
            count += sum(self._input_counts[col] for col in disabled)
        return min(count, self.total_initial_requests)

    def _connection_targets(self, col: int) -> List[Tuple[int, str]]:
        return [
            (col, "прямо вниз"), (col - 1, "влево"),
            (col + 1, "вправо"), (col - 2, "дальняя влево"),
        ][:self.connection_count]

    def _pending_inputs(self) -> List[Tuple[Neuron, Optional[Request]]]:
        if self.next_input_idx >= self.total_initial_requests:
            return []
        return [
            (entry, self._last_by_input[entry.col]) for entry in self.neurons[0]
            if entry.input_stream_enabled and self._input_counts[entry.col] < self.input_request_limits[entry.col]
        ]

    def is_finished(self) -> bool:
        if any(not request.is_finished() for request in self.all_requests):
            return False
        if self.next_input_idx >= self.total_initial_requests:
            return True
        ticks = self.poisson_schedule if self.arrival_mode == ArrivalMode.POISSON.value else self.generation_ticks
        if ticks is not None:
            return not any(tick > self.current_tick for tick in ticks)
        return not self._pending_inputs()

    def inject_initial_requests(self, tick: int) -> List[Request]:
        remaining = self.total_initial_requests - self.next_input_idx
        if remaining <= 0:
            return []
        explicit_schedule = self.generation_ticks is not None or self.arrival_mode == ArrivalMode.POISSON.value
        if explicit_schedule:
            remaining = min(remaining, self._arrivals_due(tick))
        if not remaining:
            return []

        ready = []
        for entry, previous in self._pending_inputs():
            if not entry.can_accept() or (previous is not None and previous.completed_at_tick is None):
                continue
            if (explicit_schedule and previous is None) or tick >= self._arrival_tick(entry, previous):
                ready.append(entry)
        ready.sort(key=lambda entry: (entry.col - self.input_cursor) % self.input_columns_count)
        selected = ready[:remaining]
        if selected:
            self.input_cursor = (selected[-1].col + 1) % self.input_columns_count
        arrivals = [self._new_request(entry, tick) for entry in selected]
        if explicit_schedule:
            # Запланированное поступление учитывается и при отсутствии свободного входа.
            arrivals.extend(self._new_request(None, tick) for _ in range(remaining - len(selected)))
        return arrivals

    def formula_values(self, entry: Neuron) -> dict[str, int]:
        return {
            "L": self.rows, "i": entry.col + 1,
            "rank": sum(n.input_stream_enabled and self.input_request_limits[n.col] > 0
                        for n in self.neurons[0][:entry.col + 1]),
            "start": self.generation_start_tick, "period": self.generation_period,
            "q": self.input_precisions[entry.col] or self.q_required,
        }

    def _arrival_tick(self, entry: Neuron, previous: Optional[Request]) -> int:
        if previous is None:
            return self.formulas.first_tick(self.formula_values(entry)) if self.formulas else self.generation_start_tick
        delay = self.input_periods[entry.col]
        if delay is None:
            delay = (self.formulas.pause_ticks(self.formula_values(entry))
                     if self.formulas and self.formulas.period != "period" else self.generation_period)
        return previous.completed_at_tick + delay

    def next_arrival_tick(self) -> Optional[int]:
        """Ближайшее поступление на входах, свободных в текущем такте."""
        return min((self._arrival_tick(entry, previous) for entry, previous in self._pending_inputs()
                    if previous is None or previous.completed_at_tick is not None), default=None)

    def get_candidate_neighbors(self, neuron: Neuron, request: Request) -> List[Tuple[Neuron, str]]:
        if neuron.row == self.rows - 1:
            return []
        candidates = [
            (self.neurons[neuron.row + 1][col % self.cols], direction)
            for col, direction in self._connection_targets(neuron.col)
        ]
        return self._prioritize_return(candidates, request)

    def _prioritize_return(self, candidates: List[Tuple[Neuron, str]], request: Request) -> List[Tuple[Neuron, str]]:
        """Возврат на один столбец. Дальняя связь остаётся только для обхода."""
        if not self.return_to_origin or len(candidates) < 2:
            return candidates
        vertical = candidates[0][0]
        width = self.widths[vertical.row]
        offset = (self.cols - self.widths[0]) // 2 - (self.cols - width) // 2
        origin = max(0, min(width - 1, request.origin_col + offset))
        delta = (origin - vertical.col) % width
        if delta:
            for index, (node, _) in enumerate(candidates[1:3], 1):
                distance = (origin - node.col) % width
                if min(distance, width - distance) < min(delta, width - delta):
                    candidates.insert(0, candidates.pop(index))
                    break
        return candidates

    def get_topology_info(self) -> Dict[str, Any]:
        topology = super().get_topology_info()
        return self._describe_topology(topology, "matrix16", f"Тороидальная матрица {self.cols}×{self.rows}")

    def _describe_topology(self, topology: Dict[str, Any], kind: str, name: str) -> Dict[str, Any]:
        for node in topology["nodes"]:
            node["is_output"] = node["row"] == self.rows - 1
            if node["is_output"]:
                node["output_index"] = node["col"] + 1
                node["output_protected"] = self.protect_outputs
        topology.update(
            type=kind, name=name, rows=self.rows, cols=self.cols, widths=self.widths,
            connection_count=self.connection_count,
            transit_enabled=self.transit_enabled,
            input_request_limits=self.input_request_limits,
            input_precisions=self.input_precisions,
            input_periods=self.input_periods,
            formulas=self.formulas.as_dict() if self.formulas else FormulaSettings().as_dict(),
            default_input_period=self.default_input_period(self.rows),
            arrival_period_reference="request_exit",
            output_binding="reachable_last_layer",
        )
        return topology

    def _new_request(self, entry: Optional[Neuron], tick: int) -> Request:
        request = super()._new_request(entry, tick)
        self._track_input(request)
        if entry is not None and self.input_precisions[entry.col] is not None:
            request.q_required = self.input_precisions[entry.col]
        elif entry is not None and self.formulas and self.random_q_enabled:
            ordinal = self._input_counts[entry.col]
            seed = f"{self.random_q_seed}:{ordinal}:{entry.col}"
            request.q_required = self.formulas.random_precision(self.formula_values(entry), seed)
        request.q_remaining = request.q_required
        request.service_time = self.request_duration(request.q_required, self.rows)
        request.remaining_service_time = request.service_time
        return request

    def _try_route(self, request: Request, candidates: List[Tuple[Neuron, str]]) -> Optional[Tuple[Neuron, str]]:
        """На первой подходящей связи вычисляем либо пропускаем сигнал при запасе слоёв."""
        if not self.transit_enabled:
            return super()._try_route(request, candidates)
        layers_after_step = self.rows - len(request.path) - 1
        stage = request.q_required - request.q_remaining + 1
        for target, direction in candidates:
            if layers_after_step == 0 and target.state != NeuronState.FREE:
                continue
            if request.q_remaining and target.accept_request(request, stage, single_use=self.single_use):
                return target, direction
            if request.q_remaining <= layers_after_step and target.accept_transit(request):
                return target, direction
        return None

    def _needs_route_step(self, request: Request) -> bool:
        return len(request.path) < self.rows or not request.is_pipeline_built()

    def _on_route_built(self, request: Request, last_neuron: Neuron) -> None:
        request.output_neuron = last_neuron.address
        super()._on_route_built(request, last_neuron)
        destination = "выхода" if last_neuron.is_output else "узла нижнего слоя"
        self.log_event("OUTPUT", f"Заявка #{request.id} достигла {destination} №{last_neuron.col + 1} "
                                 f"[{last_neuron.row}, {last_neuron.col}].")

    def _can_wait_for_route(self, request: Request, candidates: List[Tuple[Neuron, str]]) -> bool:
        return request.is_pipeline_built() and any(
            target.state == NeuronState.BUSY and target.is_operational and not target.pending_fault
            for target, _ in candidates
        )

    def _complete_request(self, request: Request) -> None:
        super()._complete_request(request)
        self._clear_request_trace(request)

    def _reject_at_neuron(self, request: Request, neuron: Neuron, reason: str = "") -> None:
        super()._reject_at_neuron(request, neuron, reason)
        self._clear_request_trace(request)

    def _clear_request_trace(self, request: Request) -> None:
        for address in request.path:
            node = self.get_neuron(address)
            if node.trail_request_id == request.id:
                node.trail_request_id = None
                node.trail_color = None
                if not (self.transit_enabled and self.single_use):
                    node.has_computed = False


def shaped_widths(
    shape: str, rows: int, inputs: int, growth: int,
    shrink: int = 1, shrink_start: Optional[int] = None,
    *, max_width: int = 8, mirrored: Optional[bool] = None,
) -> List[int]:
    """Строит ширины слоёв. Номер первого слоя сужения отсчитывается от единицы."""
    if shape not in {"pyramid", "rhombus"} or rows < 2:
        raise ValueError("Выберите пирамиду или ромб как минимум из двух слоёв")
    if not 1 <= inputs <= max_width or growth not in (1, 2) or shrink not in (1, 2):
        raise ValueError("Ширина должна вмещать все входы, шаг изменения 1 или 2")
    if mirrored is None:
        mirrored = shape == "rhombus" and shrink_start is None
    if mirrored:
        return [min(max_width, inputs + min(i, rows - i - 1) * growth) for i in range(rows)]
    if shape == "pyramid":
        return [min(max_width, inputs + i * growth) for i in range(rows)]

    turn = shrink_start if shrink_start is not None else (rows + 3) // 2
    if not 2 <= turn <= rows:
        raise ValueError("Начало сужения должно быть между вторым и последним слоем")
    expanding_layers = turn - 1
    narrowing_layers = rows - expanding_layers
    peak = min(max_width, inputs + (expanding_layers - 1) * growth, inputs + narrowing_layers * shrink)
    return (
        [min(peak, inputs + i * growth) for i in range(expanding_layers)]
        + [max(inputs, peak - (i + 1) * shrink) for i in range(narrowing_layers)]
    )


class ShapedArchitecture(Matrix16Architecture):
    """Общая модель пирамиды и ромба с выровненными слоями разной ширины."""

    topology_key: str
    topology_name: str
    DEFAULT_WIDTHS: List[int]
    protect_outputs = False

    def __init__(
        self, widths: Optional[List[int]] = None, q_required: Optional[int] = None,
        total_initial_requests: Optional[int] = None, single_use: bool = False,
        return_to_origin: bool = False, generation_ticks: Optional[List[int]] = None, **settings,
    ):
        profile = list(self.DEFAULT_WIDTHS if widths is None else widths)
        if len(profile) < 2 or any(width < 1 for width in profile):
            raise ValueError("Требуются как минимум два непустых слоя")
        if q_required is None:
            q_required = min(4, len(profile))
        super().__init__(q_required=q_required, total_initial_requests=total_initial_requests,
                         rows=len(profile), _widths=profile, return_to_origin=return_to_origin, **settings)
        self.single_use = single_use
        if generation_ticks is not None:
            self.set_generation_ticks(generation_ticks)

    def _layer_offset(self, row: int) -> int:
        return (self.cols - self.widths[row]) // 2

    def _links(self, row: int, col: int) -> List[Tuple[int, str, bool]]:
        width = self.widths[row + 1]
        vertical = col + self._layer_offset(row) - self._layer_offset(row + 1)
        center = max(0, min(width - 1, vertical))
        links = []
        for raw, direction in self._connection_targets(center):
            target = raw % width
            if all(link[0] != target for link in links):
                links.append((target, direction, not 0 <= raw < width))
        return links

    def get_candidate_neighbors(self, neuron: Neuron, request: Request) -> List[Tuple[Neuron, str]]:
        if neuron.row == self.rows - 1:
            return []
        candidates = [(self.neurons[neuron.row + 1][col], direction)
                      for col, direction, _ in self._links(neuron.row, neuron.col)]
        return self._prioritize_return(candidates, request)

    def get_topology_info(self) -> Dict[str, Any]:
        nodes, edges = [], []
        for row, width in enumerate(self.widths):
            for col in range(width):
                nodes.append({
                    "address": (row, col), "label": f"[{row}, {col}]", "row": row, "col": col,
                    "x": (self._layer_offset(row) + col + 0.5) / self.cols,
                    "y": (row + 0.5) / self.rows, "is_input": row == 0,
                })
                if row < self.rows - 1:
                    for i, (target, _, wrapped) in enumerate(self._links(row, col)):
                        edges.append({
                            "from": (row, col), "to": (row + 1, target), "priority": i + 1,
                            "type": self._EDGE_TYPES[i], "wrap": wrapped,
                            "color": "#4fc3f7" if i == 0 else "#546e7a",
                        })
        return self._describe_topology({"nodes": nodes, "edges": edges, "wrap_horizontal": True},
                                       self.topology_key, self.topology_name)


class PyramidalArchitecture(ShapedArchitecture):
    topology_key = "pyramidal"
    topology_name = "Пирамида"
    DEFAULT_WIDTHS = [4, 5, 6, 7, 8]


class RhomboidArchitecture(ShapedArchitecture):
    topology_key = "rhomboid"
    topology_name = "Ромб"
    DEFAULT_WIDTHS = [4, 6, 8, 6, 4]


class SimulationEngine(ToroidalGridArchitecture):
    """Алиас для обратной совместимости."""
    pass
