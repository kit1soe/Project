# Работа над НС АЦП

Симулятор децентрализованной маршрутизации для конвейерного АЦП. Стек проекта — Python, PySide6 и SQLite.
Пользовательские сценарии описаны в [README.md](README.md), режим транзита и его сравнения — в [TRANSIT.md](TRANSIT.md).

## Как вносить изменения

- Следуй [karpathy-guidelines](.agents/skills/karpathy-guidelines/SKILL.md). Сформулируй допущения и проверяемый результат, выбери простое решение и меняй только нужные строки.
- Перед правками проверь `git status` и `git diff`. Сохраняй незакоммиченные изменения пользователя и стиль окружающего кода.
- Для исправления ошибки воспроизведи её тестом. Убирай то, что стало лишним из-за твоих правок. О постороннем мёртвом коде сообщи отдельно.
- При работе через Serena проверь активный проект. Если нужно, активируй корень Project. После изменения контрактов обнови затронутые конспекты.
- Сверяйся с текущими исходниками и тестами. Исторические сводки в `.local-archive/legacy-docs/` и граф `.ua/` годятся как справка после сверки с кодом.
- Исключай `analytics/` из широких поисков и рекурсивных обходов. Для работы с архивом используй конкретный согласованный путь, для проверок — временную БД и временные каталоги экспорта.
- В Serena начни с `get_symbols_overview`, найди нужное определение через `find_symbol` и проверь вызовы через `find_referencing_symbols`. Для замены целого класса или метода используй правку по символу, для нескольких строк — точечную правку файла.
- В Serena доступны памяти `project_overview` и `conventions_and_extension_points`. Сверяй рекомендации с кодом и дополнительно проверяй подключения сигналов Qt, CLI и совместимые импорты через `models.__getattr__`.

## Карта модулей

| Модуль | Символы и назначение |
| --- | --- |
| [main.py](main.py) | `main` вызывает `run_gui`. Команды запуска — `python main.py` и `python main.py --analytics`. |
| [gui.py](gui.py) | `run_gui` проверяет `--analytics`. `MainWindow` связывает настройки, контроллер и запись истории. `TopologyCanvasWidget` и `NeuronButton` рисуют сеть и состояние каналов. |
| [controller.py](controller.py) | `SimulationController` управляет шагами, воспроизведением и сигналами для интерфейса. |
| [models.py](models.py) | `BaseArchitecture`, `Request`, `Neuron`, `SimulationSnapshot` задают такты, занятость, отказы и историю. |
| [topologies.py](topologies.py) | `ToroidalGridArchitecture`, `Matrix16Architecture`, `ShapedArchitecture`, `PyramidalArchitecture` и `RhomboidArchitecture` определяют геометрию, связи и маршрутизацию. |
| [editors.py](editors.py) | `ShapeSettings`, `edit_shape`, `edit_formulas` реализуют редакторы формы и формул. |
| [formulas.py](formulas.py) | `FormulaSettings`, `_compile` и `_value` задают проверку и вычисление пользовательских выражений. |
| [analytics_db.py](analytics_db.py) | `AnalyticsRecorder`, `SCHEMA` и `_migrate_columns` отвечают за запись, метрики и совместимость SQLite. |
| [archive_view.py](archive_view.py) | `AnalyticsPanel`, `ExperimentTable` и `DependencyChart` отвечают за выбор источника, фильтры, таблицу и график. |
| [experiment_archive.py](experiment_archive.py) | `load_experiments`, `port_counts`, `series_statistics`, `calibration_rows` и `write_excel` собирают выборки и экспортируют Excel. |
| [analytics_report.py](analytics_report.py) | `load_report_data`, `render_report` и `generate_report` читают SQLite и формируют полный HTML-отчёт. |
| [generate_analytics.py](generate_analytics.py) | `_factories` строит топологии для обычных прогонов, `generate` записывает демонстрационные сценарии. |
| [batch_experiments.py](batch_experiments.py) | `run_single` и `run_batch` считают пакетные сводки. `StudyCase`, `study_plan`, `collect_study_run` и `execute_study` ведут серии исследований. |

## Маршруты правок и контракты

- **Геометрия и настройки.** От `MainWindow._on_topo_changed` переходи к `edit_shape`, `shaped_widths`, `ShapedArchitecture._links` и `get_topology_info`. Ключи фабрик и интерфейса — `matrix16`, `pyramid`, `rhombus`. В описании топологии и архиве используются `matrix16`, `pyramidal`, `rhomboid`.
- **Поступления и отказы.** Начни с `BaseArchitecture.step_simulation`, затем проверь `Matrix16Architecture.inject_initial_requests`, `_pending_inputs`, `_arrival_tick`, `formula_values` и `FormulaSettings`. Запланированные и потактовые неисправности проверяются до поступления и движения заявок. Срок жизни `2*q + L + 2` включает такт поступления.
- **Обход и возврат.** Порядок проверяй через `get_candidate_neighbors` и `Matrix16Architecture._prioritize_return`. Возврат приближает заявку к позиции входа на один шаг с учётом ширины следующего ряда. Сверяй все три топологии.
- **Транзит.** Проверь `Matrix16Architecture._try_route`, `Neuron.accept_transit`, `Request.attach_to_neuron` и `BaseArchitecture._release_route`. На каждой связи сначала проверяется вычисление, затем транзит при достаточном запасе слоёв. Вычислитель и транзитный канал заняты независимо, последний ряд принимает один сигнал.
- **Занятость и отказ при транзите.** Транзит сохраняет `q_remaining` и счётчик обработанных заявок нейрона. Узел с отложенной поломкой перестаёт принимать новые сигналы, поломка вступает в силу после освобождения обоих каналов. Освобождение маршрута сохраняет занятость другим сигналом.
- **История.** Сверяй `SimulationSnapshot`, `_make_snapshot`, `_restore_from_snapshot`, `truncate_future` и `AnalyticsRecorder._write_snapshot`. При восстановлении оба канала ссылаются на восстановленные заявки по ID, восстанавливаются счётчики входов. Изменение в прошлом обрезает будущее и создаёт новую ветвь.
- **Интерфейс и запись.** Проверь `MainWindow._on_controller_tick`, `_on_controller_state_change` и `refresh_all`. При ускорении значимые такты проходят через `_record_request_tick`. `AnalyticsRecorder.prepare_run` откладывает создание ручного прогона до первой заявки.
- **Хранение и отчёты.** При изменении полей сверяй `_migrate_columns`, `_refresh_request_metrics`, `_refresh_run_metrics`, `_backfill_legacy_metrics` и `save_study_run`. Проверь старую схему и цепочку `load_experiments` → `AnalyticsPanel` → `write_excel`, а для полного HTML — `load_report_data`. Передача отражается в `requests.transit_path_json` и `neuron_states.transit_request_id`.
- **Источники архива.** Смотри `AnalyticsPanel._list_sources` и `_database`. Датированные серии идут от новых к старым, внутри даты первой идёт база `protected/full.sqlite`. Каждая серия открывается отдельно в режиме только чтения.
- **Прогоны.** `run_batch` через `run_single` и `generate_analytics._factories` создаёт агрегаты CSV и HTML, с включённым возвратом после обхода. `--study` печатает план, `--study … --execute` загружает его в `execute_study`, который сохраняет компактный повтор одной транзакцией и пропускает уже записанные пары «серия, повтор». Для сравнения полной и компактной симуляций используй малый сценарий с фиксированными seed.

## Проверки

Запускай из корня проекта после установки зависимостей из [requirements.txt](requirements.txt).

```bash
python -m unittest -q
```

Регрессионные проверки находятся в `tests/test_routing_regressions.py`, `tests/test_analytics_regressions.py` и `tests/test_gui_regressions.py`. После проверки просмотри итоговый diff и укажи, какие сценарии прошли и что осталось непроверенным.

Для проверок GUI используй `tests.test_simulation.gui_window` из [tests/test_simulation.py](tests/test_simulation.py). Контекстный менеджер включает `QT_QPA_PLATFORM=offscreen` и по умолчанию подставляет временную SQLite.
Для локального прогона CLI укажи временный `--db` или `--output-dir` по режиму команды.
