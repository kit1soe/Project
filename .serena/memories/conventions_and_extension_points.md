# Правки и проверки

Начинай с AGENTS.md и karpathy-guidelines. Выбирай минимальное изменение по контракту. Ищи символы и ссылки через Serena, затем проверяй сигналы Qt, динамические обращения, импорты через models.__getattr__, тесты и CLI.

- GUI — MainWindow._init_ui, _on_topo_changed, _on_controller_tick, _on_controller_state_change, refresh_all. Ускоренная запись значимых тактов идёт через _record_request_tick.
- Поступления — Matrix16Architecture.inject_initial_requests, _pending_inputs, _arrival_tick, formula_values и formulas.FormulaSettings. Для формы сверь shaped_widths, _links и get_topology_info.
- Транзит — _try_route, Neuron.accept_transit, Request.attach_to_neuron и BaseArchitecture._release_route. Проверь оба канала в GUI, снимках и SQLite.
- Перемотка — SimulationSnapshot, _make_snapshot, _restore_from_snapshot, truncate_future и AnalyticsRecorder._write_snapshot. Восстанавливай ссылки нейронов на заявки по ID и счётчики входов.
- Метрики — _refresh_request_metrics, _refresh_run_metrics, _backfill_legacy_metrics, save_study_run. Проверь старую схему, изолированную временную БД и выборку load_experiments.
- Обычные пакеты — batch_experiments.run_single/run_batch и generate_analytics._factories. Исследования — StudyCase.build, study_plan, collect_study_run, execute_study. Сравнивай полную и компактную симуляции на малом примере с фиксированными seed.

Из корня запускай python -m unittest -q. GUI-тестам помогает tests.test_simulation.gui_window с offscreen и временной базой. Исключай analytics/ из широкого обхода. Для исследования выбирай конкретные согласованные данные. Исторические сводки и граф .ua/ сверяй с текущим кодом.