# НС АЦП — архитектура

Python, PySide6, SQLite. main.main → gui.run_gui → MainWindow → SimulationController. Ключи интерфейса и фабрик — matrix16, pyramid, rhombus. В описании топологии и архиве используются matrix16, pyramidal, rhomboid.

В models.py BaseArchitecture.step_simulation применяет запланированные и потактовые неисправности до поступлений, затем продвигает ранее принятые заявки, учитывает время жизни и записывает снимок. Request хранит q_required, q_remaining, path, transit_path, waiting_ticks и сроки. Neuron различает current_request и transit_request. Транзит не уменьшает q_remaining. Отложенная поломка вступает в силу после освобождения обоих каналов.

В topologies.py ToroidalGridArchitecture наследует BaseArchitecture, Matrix16Architecture расширяет тор. ShapedArchitecture наследует матрицу и меняет геометрию для PyramidalArchitecture и RhomboidArchitecture. У рабочих топологий защищены входы, у матрицы также выходы. Срок жизни 2*q + L + 2 включает такт поступления. Выбор связи и возможность транзита задают get_candidate_neighbors, _prioritize_return и _try_route.

В gui.py NeuronButton показывает состояние, TopologyCanvasWidget строит схему, MainWindow связывает настройки, события контроллера и запись в архив. editors.py содержит диалоги формы и формул. archive_view.AnalyticsPanel управляет источниками и выборками.

В analytics_db.py AnalyticsRecorder ведёт рабочую SQLite-базу. prepare_run откладывает создание ручного прогона до поступления заявки. record_snapshot обновляет текущую ветвь истории. save_study_run атомарно сохраняет компактный повтор. experiment_archive.py загружает эксперименты, считает статистику и формирует Excel. См. также `mem:conventions_and_extension_points`.