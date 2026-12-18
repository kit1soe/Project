"""Пакетные headless-эксперименты НС АЦП.

В режиме --study без --execute выводит только план. Завершённые повторы
сохраняются в SQLite. Обычный режим сохраняет CSV и HTML.

Пример:

    python batch_experiments.py --requests 100,500,1000 \
        --q 3,4 --lambdas 0.25,0.5,1.0 --fault-counts 0,1,2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Optional

from controller import SimulationController
from experiment_archive import CALIBRATION, SURVIVAL_TARGET, survival_metrics
from formulas import FormulaSettings
from generate_analytics import _factories
from models import ArrivalMode, BaseArchitecture, NeuronState, RequestStatus
from topologies import Matrix16Architecture, PyramidalArchitecture, RhomboidArchitecture, shaped_widths, vulnerable_count


@dataclass(frozen=True)
class StudyCase:
    """Фиксированные условия серии. Номера отключённых входов начинаются с 1."""

    topology: str
    layers: int
    inputs: int
    probability: float
    factor: str = "Базовая конфигурация"
    links: int = 3
    disabled: tuple[int, ...] = ()
    growth: int = 1
    shrink: int = 1
    turn: int | None = None
    initial: tuple[int, int] = (0, 0)
    per_input: int = 100_000
    interval: int = 1_000
    seed: int = 20261212

    def __post_init__(self):
        if self.topology not in ("matrix16", "pyramid", "rhombus") or not 12 <= self.layers <= 16:
            raise ValueError("Для серии нужны известная топология и 12–16 слоёв")
        if not 4 <= self.inputs <= 8 or (self.topology == "matrix16" and self.inputs != 8):
            raise ValueError("У матрицы 8 входов, у остальных топологий от 4 до 8")
        if self.links not in (2, 3, 4) or not 0 <= self.probability <= 1:
            raise ValueError("Проверьте число связей и вероятность")
        if self.per_input < 1 or self.interval < 1:
            raise ValueError("Число заявок и шаг срезов должны быть положительными")
        if (len(set(self.disabled)) != len(self.disabled) or len(self.disabled) > min(4, self.inputs - 1)
                or any(not 1 <= i <= self.inputs for i in self.disabled)):
            raise ValueError("Проверьте номера отключённых входов")
        capacity = vulnerable_count(self.widths, protect_outputs=self.topology == "matrix16")
        if not 0 <= self.initial[0] <= self.initial[1] <= capacity + len(self.disabled):
            raise ValueError("Начальное число ограничений превышает размер сети")

    @property
    def widths(self) -> list[int]:
        if self.topology == "matrix16":
            return [8] * self.layers
        return shaped_widths(self.topology, self.layers, self.inputs, self.growth, self.shrink, self.turn,
                             max_width=8, mirrored=self.topology == "rhombus" and self.turn is None)

    @property
    def key(self) -> str:
        settings = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(settings).hexdigest()[:20]

    def build(self, repetition: int, *, compact: bool = True):
        seeds = random.Random(f"{self.seed}:repeat:{repetition}")
        q_seed, initial_seed, dynamic_seed = [seeds.randrange(2**63) for _ in range(3)]
        limits = [0 if i in self.disabled else self.per_input for i in range(1, self.inputs + 1)]
        settings = dict(input_request_limits=limits, connection_count=self.links,
                        return_to_origin=True, formulas=FormulaSettings(first="rank"))
        if self.topology == "matrix16":
            arch = Matrix16Architecture(rows=self.layers, **settings)
        else:
            cls = PyramidalArchitecture if self.topology == "pyramid" else RhomboidArchitecture
            arch = cls(widths=self.widths, **settings)
        arch.compact = compact
        arch.set_history_enabled(not compact)
        for port in self.disabled:
            arch.toggle_neuron_fault(0, port - 1)
        arch.set_random_q(True, min_q=4, max_q=self.layers, seed=q_seed)
        # Поток занимает место в стартовом лимите, но в статистику поломок не попадает.
        low, high = self.initial
        off = len(self.disabled)
        count = random.Random(f"{initial_seed}:count").randint(max(low, off), max(high, off)) - off
        initial = arch.randomize_faults(count=count, seed=initial_seed)
        arch.set_tick_faults(self.probability, seed=dynamic_seed)
        return arch, {"q_seed": q_seed, "initial_seed": initial_seed, "fault_seed": dynamic_seed,
                      "initial_nodes": initial, "initial_count": len(initial)}


def study_plan(*, calibration: bool, probability: Optional[float] = None, **settings) -> list[StudyCase]:
    """Сначала калибровка. В основной серии каждый вариант строится заново от базы."""
    if not calibration and probability is None:
        raise ValueError("Для основной серии укажите вероятность после калибровки")
    levels = (1e-5, 1e-6, 1e-7, 1e-8) if probability is None else (probability,)
    cases = []
    for layers in range(12, 17):
        for topology in ("matrix16", "pyramid", "rhombus"):
            base = StudyCase(topology, layers, 8 if topology == "matrix16" else 4,
                             levels[0], **settings)
            if calibration:
                cases.extend(replace(base, factor=CALIBRATION, probability=p, initial=(0, 0))
                             for p in levels)
                continue
            cases.append(base)
            cases.append(replace(base, factor="Контроль без отказов", probability=0, initial=(0, 0)))
            for n in range(1, base.inputs // 2 + 1):
                disabled = tuple(range(1, 2 * n, 2))
                cases.append(replace(base, factor="Дополнительные каналы", disabled=disabled))
            for links in (2, 4):
                cases.append(replace(base, factor="Число связей", links=links))
            for p in (1e-6, 1e-5, 1e-4, 1e-3):
                if p != base.probability:
                    cases.append(replace(base, factor="Вероятность за такт", probability=p))
            if base.initial != (1, 20):
                cases.append(replace(base, factor="Стартовые неисправности", initial=(1, 20)))
            if topology == "matrix16":
                continue
            # Проверяем реальную форму. При восьми входах рост 1 и 2 даёт один профиль.
            profiles = {tuple(base.widths)}
            for inputs in range(4, 9):
                for growth in (1, 2):
                    variant = replace(base, factor="Входы и расширение", inputs=inputs, growth=growth,
                                      shrink=growth if topology == "rhombus" else 1)
                    if tuple(variant.widths) not in profiles:
                        profiles.add(tuple(variant.widths))
                        cases.append(variant)
            if topology == "rhombus":
                middle = layers // 2 + 1
                for turn in (middle - 1, middle, middle + 1):
                    for shrink in (1, 2):
                        variant = replace(base, factor="Начало и шаг сужения", turn=turn, shrink=shrink)
                        if tuple(variant.widths) not in profiles:
                            profiles.add(tuple(variant.widths))
                            cases.append(variant)
    return cases


def collect_study_run(case: StudyCase, repetition: int):
    """Та же модель такта, с накоплением итогов вместо копий завершённых заявок."""
    arch, stats = case.build(repetition)
    incoming = [[0, 0, 0] for _ in range(case.inputs)]  # принято, выпущено, отказано
    outgoing = [0] * case.widths[-1]
    blocked = [0] * case.layers
    duration_histogram = Counter()
    rejections = Counter()
    reroutes = path_length = wait = active_peak = completed_with_faults = 0
    first_rejection = None
    samples = []

    def sample():
        faulty = sum(not n.is_operational for n in arch.all_neurons())
        samples.append((arch.current_tick, arch.total_generated, arch.completed_count, arch.rejected_count, faulty))

    sample()
    next_sample = case.interval
    while not arch.is_finished():
        # Когда все пути уже построены, меняются только таймеры. Не перескакиваем
        # через поступление, завершение, срез или отказ, даже в пустой сети.
        if all(req.output_neuron is not None for req in arch.all_requests):
            arrival = arch.next_arrival_tick()
            event = min(arch.tick_faults.due, default=next_sample)
            deadline = min((arch.current_tick + req.remaining_service_time for req in arch.all_requests),
                           default=next_sample)
            skip = min(next_sample, event, arrival or next_sample, deadline) - arch.current_tick - 1
            if skip > 0:
                for req in arch.all_requests:
                    req.remaining_service_time -= skip
                arch.current_tick += skip
        arch.step_simulation()
        active = []
        for req in arch.all_requests:
            if not req.is_finished():
                active.append(req)
                continue
            row = incoming[req.origin_col]
            row[0] += 1
            if req.status == RequestStatus.COMPLETED:
                row[1] += 1
                outgoing[req.output_neuron[1]] += 1
                # Отложенная неисправность вступает в силу в такт освобождения пути.
                completed_with_faults += any(not arch.neurons_map[a].is_operational for a in req.path)
            else:
                row[2] += 1
                # Путь проходит ровно один ряд за шаг, следующий ряд не был занят.
                blocked[len(req.path)] += 1
                rejections[req.rejection_reason] += 1
                if first_rejection is None:
                    first_rejection = arch.current_tick
            duration_histogram[req.completed_at_tick - req.created_at_tick + 1] += 1
            wait += req.waiting_ticks
            path_length += len(req.path)
            reroutes += sum(a[1] != b[1] for a, b in zip(req.path, req.path[1:]))
        arch.all_requests = active
        active_peak = max(active_peak, len(active))
        if arch.current_tick == next_sample:
            sample()
            next_sample += case.interval
    if samples[-1][0] != arch.current_tick:
        sample()
    if (arch.total_generated != arch.total_initial_requests or sum(outgoing) != arch.completed_count
            or arch.completed_count + arch.rejected_count != arch.total_generated):
        raise RuntimeError("Нарушен баланс заявок в серии " + case.key)

    # В режиме «Все» для каждого узла число испытаний равно такту первого
    # срабатывания либо длине прогона. Такт с отложенным отказом входит в счётчик.
    initial = set(stats["initial_nodes"])
    triggered = {(r, c): tick for tick, r, c in arch.tick_faults.triggered}
    layers = []
    for row in arch.neurons:
        eligible = [n for n in row if n.row and not n.output_protected and n.address not in initial]
        checks = sum(triggered.get(n.address, arch.current_tick) for n in eligible)
        hits = sum(n.address in triggered for n in eligible)
        layers.append((len(row), sum(n.address in initial for n in row), checks, hits))
    stats.update(survival_metrics(arch.widths, samples[-1][-1], protect_outputs=arch.protect_outputs))
    stats.update(inputs=incoming, outputs=outgoing, layers=layers, blocked=blocked, first_rejection=first_rejection,
                 first_dynamic=min(triggered.values(), default=None), rejection_reasons=dict(rejections),
                 durations=dict(duration_histogram), waiting_ticks=wait, reroutes=reroutes,
                 path_length=path_length, active_peak=active_peak, completed_with_faults=completed_with_faults,
                 worked_neurons=sum(n.processed_requests_count > 0 for n in arch.all_neurons()))
    return arch, stats, samples


def execute_study(cases: list[StudyCase], db_path: Path, repeats: int = 8, workers: int = 1) -> None:
    """Запись завершённых прогонов одним процессом. При повторном запуске пропускаем готовые."""
    from concurrent.futures import ProcessPoolExecutor
    from analytics_db import AnalyticsRecorder

    if repeats < 1 or workers < 1:
        raise ValueError("Число повторов и процессов должно быть положительным")
    with AnalyticsRecorder(db_path) as recorder:
        done = set(map(tuple, recorder.db.execute("SELECT case_id,repetition FROM study_runs")))
        jobs = [(case, i) for case in cases for i in range(1, repeats + 1) if (case.key, i) not in done]
        if not jobs:
            return
        def save(case, i, result):
            recorder.save_study_run(case.key, i, asdict(case), *result)
            print(f"{case.key} · {case.factor} · повтор {i}/{repeats}", flush=True)

        if workers == 1:
            for case, i in jobs:
                save(case, i, collect_study_run(case, i))
        else:
            from concurrent.futures import FIRST_COMPLETED, wait
            with ProcessPoolExecutor(max_workers=workers) as pool:
                # Ограничиваем число результатов в памяти, пока SQLite занят записью.
                queue = iter(jobs)
                pending = {}
                while True:
                    while len(pending) < workers * 2 and (job := next(queue, None)):
                        pending[pool.submit(collect_study_run, *job)] = job
                    if not pending:
                        break
                    ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in ready:
                        case, i = pending.pop(future)
                        save(case, i, future.result())


@dataclass
class BatchResult:
    topology: str
    q_required: int
    request_count: int
    arrival_mode: str
    arrival_rate: float
    arrival_seed: Optional[int]
    failure_count: int
    failure_mode: str
    run_index: int
    ticks: int
    generated: int
    completed: int
    rejected: int
    rejection_probability: float
    mean_path_length: float
    mean_completed_path_length: float
    mean_duration_ticks: Optional[float]
    utilization: float
    active_peak: int
    throughput_per_tick: float
    faulty_neurons: int
    applied_fault_events: int
    timed_out: bool


def _parse_list(value: str, cast):
    values = []
    for raw in value.split(","):
        raw = raw.strip()
        if not raw:
            continue
        values.append(cast(raw))
    if not values:
        raise ValueError(f"Пустой список параметров: {value!r}")
    return values


def _factory_map() -> dict[str, object]:
    return dict(_factories())


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else 0.0


def run_single(
    topology: str,
    q_required: int,
    request_count: int,
    *,
    arrival_mode: str = ArrivalMode.POISSON.value,
    arrival_rate: float = 0.5,
    arrival_seed: Optional[int] = 0,
    failure_count: int = 0,
    failure_mode: str = "immediate",
    run_index: int = 1,
    fault_seed: Optional[int] = None,
    max_ticks: int = 20_000,
) -> BatchResult:
    """Запустить один сценарий и вернуть агрегированные показатели."""
    factories = _factory_map()
    if topology not in factories:
        raise ValueError(f"Неизвестная топология: {topology}")
    if q_required < 1:
        raise ValueError("q_required должен быть положительным")
    if request_count < 1:
        raise ValueError("request_count должен быть положительным")
    if failure_count < 0:
        raise ValueError("failure_count не может быть отрицательным")
    if failure_mode not in {"immediate", "scheduled"}:
        raise ValueError("failure_mode должен быть immediate или scheduled")

    factory = factories[topology]
    architecture: BaseArchitecture = factory(q_required, request_count, True)  # type: ignore[operator]
    architecture.set_arrival_process(
        mode=arrival_mode,
        rate=arrival_rate,
        seed=arrival_seed,
    )
    # История нужна интерактивной GUI, но для 100/500/1000 заявок превращается
    # в квадратичный расход памяти. Начальный снимок оставляем для совместимых
    # вызовов контроллера, последующие не сохраняем.
    architecture.set_history_enabled(False)
    controller = SimulationController(architecture)

    effective_fault_seed = fault_seed if fault_seed is not None else (
        arrival_seed + 1 if arrival_seed is not None else None
    )
    if failure_count:
        if failure_mode == "scheduled":
            architecture.schedule_random_faults(
                count=failure_count,
                probability=1.0,
                seed=effective_fault_seed,
            )
        else:
            architecture.randomize_faults(
                count=failure_count,
                probability=1.0,
                seed=effective_fault_seed,
            )

    steps = 0
    busy_ticks = 0
    active_peak = 0
    while not architecture.is_finished() and steps < max_ticks:
        controller.step_forward()
        steps += 1
        active = sum(
            1 for request in architecture.all_requests
            if request.status.name == "IN_PROGRESS"
        )
        active_peak = max(active_peak, active)
        busy_ticks += sum(
            1 for neuron in architecture.all_neurons()
            if neuron.state == NeuronState.BUSY
        )

    requests = list(architecture.all_requests)
    generated = len(requests)
    completed = sum(request.status.name == "COMPLETED" for request in requests)
    rejected = sum(request.status.name == "REJECTED" for request in requests)
    paths = [float(len(request.path)) for request in requests]
    completed_paths = [
        float(len(request.path)) for request in requests
        if request.status.name == "COMPLETED"
    ]
    durations = [
        float(request.completed_at_tick - request.created_at_tick + int(architecture.requires_output))
        for request in requests
        if request.completed_at_tick is not None
        and request.status.name == "COMPLETED"
    ]
    neuron_count = max(1, len(architecture.all_neurons()))
    utilization = busy_ticks / max(1, neuron_count * steps)
    fault_events = sum(1 for entry in architecture.logs if entry["type"] == "FAULT")
    faulty_neurons = sum(1 for neuron in architecture.all_neurons() if not neuron.is_operational)

    return BatchResult(
        topology=topology,
        q_required=q_required,
        request_count=request_count,
        arrival_mode=arrival_mode.value if isinstance(arrival_mode, ArrivalMode) else str(arrival_mode),
        arrival_rate=float(arrival_rate),
        arrival_seed=arrival_seed,
        failure_count=failure_count,
        failure_mode=failure_mode if failure_count else "none",
        run_index=run_index,
        ticks=steps,
        generated=generated,
        completed=completed,
        rejected=rejected,
        rejection_probability=round(rejected / max(1, generated), 6),
        mean_path_length=_mean(paths),
        mean_completed_path_length=_mean(completed_paths),
        mean_duration_ticks=round(sum(durations) / len(durations), 4) if durations else None,
        utilization=round(utilization, 6),
        active_peak=active_peak,
        throughput_per_tick=round(completed / max(1, steps), 6),
        faulty_neurons=faulty_neurons,
        applied_fault_events=fault_events,
        timed_out=not architecture.is_finished(),
    )


def run_batch(
    *,
    output_dir: str | Path,
    request_counts: Iterable[int] = (100,),
    q_values: Iterable[int] = (4,),
    arrival_rates: Iterable[float] = (0.5,),
    failure_counts: Iterable[int] = (0, 1, 2),
    arrival_mode: str = ArrivalMode.POISSON.value,
    failure_mode: str = "immediate",
    repetitions: int = 1,
    seed: int = 20261113,
    max_ticks: int = 20_000,
    topologies: Optional[Iterable[str]] = None,
) -> tuple[list[dict[str, object]], Path, Path]:
    """Выполнить сетку экспериментов и сохранить CSV/HTML."""
    if repetitions < 1:
        raise ValueError("repetitions должен быть положительным")
    names = list(topologies) if topologies is not None else list(_factory_map())
    rows: list[dict[str, object]] = []
    run_index = 0
    for request_count in request_counts:
        for q_required in q_values:
            for arrival_rate in arrival_rates:
                for failure_count in failure_counts:
                    for repetition in range(repetitions):
                        run_index += 1
                        arrival_seed = seed + run_index
                        for topology in names:
                            result = run_single(
                                topology,
                                q_required,
                                request_count,
                                arrival_mode=arrival_mode,
                                arrival_rate=arrival_rate,
                                arrival_seed=arrival_seed,
                                failure_count=failure_count,
                                failure_mode=failure_mode,
                                run_index=repetition + 1,
                                fault_seed=seed + 10_000 + run_index,
                                max_ticks=max_ticks,
                            )
                            rows.append(asdict(result))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "results.csv"
    html_path = output_dir / "report.html"
    _write_csv(rows, csv_path)
    _write_html_report(rows, html_path)
    return rows, csv_path, html_path


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _svg_plot(rows: list[dict[str, object]], *, title: str) -> str:
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get("timed_out"):
            continue
        label = str(row["topology"])
        grouped[label][int(row["failure_count"])].append(float(row["rejection_probability"]))
    fault_values = sorted({fault for series in grouped.values() for fault in series})

    width, height = 900, 360
    left, right, top, bottom = 70, 25, 45, 55
    plot_w, plot_h = width - left - right, height - top - bottom
    x_max = max(fault_values or [1])
    y_max = 1.0
    colors = ["#00bcd4", "#ffca28", "#66bb6a", "#ef5350", "#ab47bc", "#ff7043", "#8d6e63", "#26a69a", "#5c6bc0"]

    def point(fault: int, value: float) -> tuple[float, float]:
        x = left + (fault / x_max) * plot_w if x_max else left
        y = top + plot_h - (value / y_max) * plot_h
        return x, y

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
        '<rect width="100%" height="100%" fill="#121820"/>',
        f'<text x="{left}" y="25" fill="#e6edf3" font-size="16">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width-right}" y2="{top + plot_h}" stroke="#90a4ae"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#90a4ae"/>',
        f'<text x="{width/2:.0f}" y="{height-12}" fill="#90a4ae" text-anchor="middle">число отказов</text>',
        f'<text x="15" y="{top + plot_h/2:.0f}" fill="#90a4ae" transform="rotate(-90 15 {top + plot_h/2:.0f})" text-anchor="middle">Pотк</text>',
    ]
    for fault in fault_values or [0]:
        x, _ = point(fault, 0)
        parts.append(f'<line x1="{x:.1f}" y1="{top + plot_h}" x2="{x:.1f}" y2="{top + plot_h + 5}" stroke="#90a4ae"/>')
        parts.append(f'<text x="{x:.1f}" y="{top + plot_h + 20}" fill="#90a4ae" text-anchor="middle" font-size="11">{fault}</text>')
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top + plot_h - fraction * plot_h
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" fill="#90a4ae" text-anchor="end" font-size="11">{fraction*y_max:.2f}</text>')
    for index, (label, series) in enumerate(sorted(grouped.items())):
        coords = [point(fault, sum(values) / len(values)) for fault, values in sorted(series.items())]
        if not coords:
            continue
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        color = colors[index % len(colors)]
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        x, y = coords[-1]
        parts.append(f'<text x="{min(width-right, x+8):.1f}" y="{y-4:.1f}" fill="{color}" font-size="11">{html.escape(label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _write_html_report(rows: list[dict[str, object]], path: Path) -> None:
    groups: dict[tuple[int, float, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(int(row["q_required"]), float(row["arrival_rate"]), int(row["request_count"]))].append(row)

    plots = []
    for (q_required, arrival_rate, request_count), group in sorted(groups.items()):
        title = f"Pотк по топологиям · N={request_count}, q={q_required}, λ={arrival_rate:g}"
        plots.append(_svg_plot(group, title=title))

    headers = list(rows[0]) if rows else []
    table = ""
    if rows:
        head = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
        body = []
        for row in rows:
            body.append("<tr>" + "".join(f"<td>{html.escape(str(row.get(header, '')))}</td>" for header in headers) + "</tr>")
        table = f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"

    sections = []
    for (q_required, arrival_rate, request_count), plot in zip(sorted(groups), plots):
        title = f"N={request_count}, q={q_required}, λ={arrival_rate:g}"
        sections.append(f"<h2>{html.escape(title)}</h2>{plot}")

    content = """<!doctype html>
<meta charset="utf-8">
<title>НС АЦП — пакетные эксперименты</title>
<style>
body{font-family:system-ui,sans-serif;background:#0d1117;color:#e6edf3;margin:24px}
h1{font-size:22px} h2{font-size:16px;color:#90a4ae;margin-top:28px}
svg{max-width:100%;border:1px solid #263241;margin:8px 0 20px}
table{border-collapse:collapse;font-size:11px;display:block;overflow:auto;max-height:520px}
th,td{border:1px solid #303b49;padding:4px 6px;white-space:nowrap}
th{position:sticky;top:0;background:#161d26}
</style>
<h1>Пакетные эксперименты НС АЦП</h1>
<p>Вероятность отказа равна числу отклонённых заявок, делённому на число сгенерированных. Графики показывают среднее по завершённым повторам.</p>
""" + "".join(sections) + table
    path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Пакетная статистика НС АЦП без GUI")
    parser.add_argument("--output-dir", type=Path, default=Path("analytics") / "batch")
    parser.add_argument("--requests", default="100", help="N через запятую, например 100,500,1000")
    parser.add_argument("--q", dest="q_values", default="4", help="q через запятую")
    parser.add_argument("--lambdas", default="0.5", help="λ через запятую")
    parser.add_argument("--fault-counts", default="0,1,2", help="число отказов через запятую")
    parser.add_argument("--topologies", default="", help="ограничить топологии, через запятую")
    parser.add_argument("--mode", choices=[mode.value for mode in ArrivalMode], default=ArrivalMode.POISSON.value)
    parser.add_argument("--fault-mode", choices=["immediate", "scheduled"], default="immediate")
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--max-ticks", type=int, default=20_000)
    parser.add_argument("--study", choices=("calibration", "main"), help="Предпросмотр плана серий")
    parser.add_argument("--execute", action="store_true", help="Выполнить план --study")
    parser.add_argument("--probability", type=float, help="Один уровень калибровки или базовая вероятность серии")
    parser.add_argument("--initial", type=int, nargs=2, metavar=("MIN", "MAX"), default=(0, 0),
                        help="Диапазон стартового лимита с учётом отключённых потоков в основной серии")
    parser.add_argument("--per-input", type=int, default=100_000)
    parser.add_argument("--interval", type=int, default=1000, help="Шаг срезов в тактах")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--db", type=Path, default=Path(__file__).with_name("analytics") / "simulation.sqlite")
    args = parser.parse_args()

    if args.study:
        if args.study == "calibration" and any(args.initial):
            parser.error("Калибровка выполняется без стартовых неисправностей")
        try:
            cases = study_plan(calibration=args.study == "calibration", probability=args.probability,
                               per_input=args.per_input, interval=args.interval, seed=args.seed,
                               initial=tuple(args.initial))
        except ValueError as exc:
            parser.error(str(exc))
        repeats = 8 if args.repetitions is None else args.repetitions
        if args.execute:
            execute_study(cases, args.db, repeats, args.workers)
        else:
            for case in cases:
                preview = dict(asdict(case), widths=case.widths, key=case.key)
                if case.factor == CALIBRATION:
                    preview.update(target_survival=SURVIVAL_TARGET,
                                   vulnerable=vulnerable_count(case.widths, protect_outputs=case.topology == "matrix16"))
                print(json.dumps(preview, ensure_ascii=False))
            print(f"Конфигураций {len(cases)}, повторов {repeats}. Только предпросмотр.")
        return
    if args.execute:
        parser.error("--execute требует --study")
    topologies = [item.strip() for item in args.topologies.split(",") if item.strip()] or None
    rows, csv_path, html_path = run_batch(
        output_dir=args.output_dir,
        request_counts=_parse_list(args.requests, int),
        q_values=_parse_list(args.q_values, int),
        arrival_rates=_parse_list(args.lambdas, float),
        failure_counts=_parse_list(args.fault_counts, int),
        arrival_mode=args.mode,
        failure_mode=args.fault_mode,
        repetitions=1 if args.repetitions is None else args.repetitions,
        seed=args.seed,
        max_ticks=args.max_ticks,
        topologies=topologies,
    )
    print(f"Строк результатов: {len(rows)}")
    print(f"CSV: {csv_path}")
    print(f"Отчёт: {html_path}")


if __name__ == "__main__":
    main()
