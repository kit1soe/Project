"""Dialogs for editing topology profiles and simulation formulas."""

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox, QLabel, QLineEdit, QPushButton, QSpinBox

from formulas import FormulaSettings
from topologies import Matrix16Architecture, shaped_widths


MAX_SHAPE_DIMENSION = 64


@dataclass(frozen=True)
class ShapeSettings:
    layers: int = 16
    inputs: int = 4
    growth: int = 1
    shrink: int = 1
    shrink_start: int | None = None
    max_width: int = 8
    mirrored: bool = False

    def widths(self, kind: str) -> list[int]:
        if kind == "matrix16":
            return [Matrix16Architecture.COLS] * self.layers
        return shaped_widths(
            kind, self.layers, self.inputs, self.growth, self.shrink, self.shrink_start,
            max_width=self.max_width, mirrored=self.mirrored,
        )


def edit_shape(parent, kind: str, current: ShapeSettings) -> ShapeSettings | None:
    dialog = QDialog(parent)
    dialog.setWindowTitle("Форма топологии")
    dialog.setMinimumWidth(420)
    form = QFormLayout(dialog)

    def field(name, low, high, value):
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setValue(value)
        form.addRow(name, spin)
        return spin

    matrix = kind == "matrix16"
    low, high = (Matrix16Architecture.MIN_ROWS, Matrix16Architecture.ROWS) if matrix else (2, MAX_SHAPE_DIMENSION)
    layers = field("Длина, слоёв", low, high, current.layers)
    inputs = growth = width = mirror = shrink = start = None
    if not matrix:
        inputs = field("Ширина входного ряда", 1, MAX_SHAPE_DIMENSION, current.inputs)
        width = field("Предел ширины ряда", 1, MAX_SHAPE_DIMENSION, current.max_width)
        growth = field("Добавлять на слой", 1, 2, current.growth)
        mirror = QCheckBox("Зеркальное сужение")
        mirror.setChecked(current.mirrored)
        mirror.setToolTip("Нижняя половина повторяет верхнюю в обратном порядке.")
        form.addRow(mirror)
        if kind == "rhombus":
            shrink = field("Убавлять на слой", 1, 2, current.shrink)
            first_shrink = current.shrink_start or (current.layers + 3) // 2
            start = field("Первый слой сужения", 2, current.layers, first_shrink)

    def settings() -> ShapeSettings:
        return ShapeSettings(
            layers=layers.value(),
            inputs=inputs.value() if inputs else current.inputs,
            growth=growth.value() if growth else current.growth,
            shrink=shrink.value() if shrink else current.shrink,
            shrink_start=start.value() if start else current.shrink_start,
            max_width=width.value() if width else current.max_width,
            mirrored=mirror.isChecked() if mirror else current.mirrored,
        )

    preview = QLabel()
    preview.setWordWrap(True)
    form.addRow("Ширины по слоям", preview)

    def update_preview() -> None:
        if width:
            if inputs.value() > width.value():
                width.setValue(min(MAX_SHAPE_DIMENSION, inputs.value() + 2 * growth.value()))
            width.setMinimum(inputs.value())
        if start and shrink:
            start.setMaximum(layers.value())
            manual = not mirror.isChecked()
            start.setEnabled(manual)
            shrink.setEnabled(manual)
        widths = settings().widths(kind)
        counts = " → ".join(map(str, widths))
        peak = max(widths)
        text = f"Вход: {widths[0]} · Пик: {peak} · Низ: {widths[-1]}\n{counts}"
        if width and peak == widths[0]:
            if width.value() == inputs.value():
                text += "\nДля расширения нужен предел ширины больше входного ряда."
            elif layers.value() == 2:
                text += "\nДля расширения с зеркальным низом нужно хотя бы три слоя."
            else:
                text += "\nДля расширения начни сужение позже."
        preview.setText(text)

    for spin in (layers, inputs, width, growth, shrink, start):
        if spin:
            spin.valueChanged.connect(update_preview)
    if mirror:
        mirror.toggled.connect(update_preview)
    update_preview()

    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    return settings() if dialog.exec() == QDialog.Accepted else None


def edit_formulas(
    parent, current: FormulaSettings, values: dict[str, int], *, precision_only: bool = False,
) -> FormulaSettings | None:
    dialog = QDialog(parent)
    dialog.setWindowTitle("Случайная разрядность" if precision_only else "Формулы симуляции")
    dialog.setMinimumWidth(505)
    form = QFormLayout(dialog)
    defaults = FormulaSettings().as_dict()
    current_values = current.as_dict()
    titles = {
        "first": "Такт первой заявки",
        "period": "Пауза после выпуска",
        "precision": "Случайная разрядность q",
    }
    fields = {}
    for key, title in titles.items():
        if precision_only and key != "precision":
            continue
        edit = QLineEdit(current_values[key])
        edit.setMaxLength(160)
        form.addRow(title, edit)
        fields[key] = edit

    default_group = QGroupBox("Формулы по умолчанию")
    default_layout = QFormLayout(default_group)
    layers = values["L"]
    baseline_pause = Matrix16Architecture.default_input_period(layers)
    default_help = {
        "first": f"{defaults['first']} (стандартно 1-й такт)",
        "period": f"{defaults['period']} · 3*L + 3 = {baseline_pause} т. при L = {layers}",
        "precision": defaults["precision"],
    }
    for key in fields:
        label = QLabel(default_help[key])
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        default_layout.addRow(titles[key], label)
    if not precision_only:
        default_layout.addRow("Время жизни", QLabel("2*q + L + 2 тактов, включая ожидание пути"))
    form.addRow(default_group)

    variables = "L — число слоёв, i — номер входа, rank — номер среди включённых входов."
    precision_note = "Разрядность рассчитывается заново при каждом поступлении. При L < 4 стандартная q равна L."
    arrivals = (
        f"start = {values['start']} — первый такт из параметров. period = {values['period']} — пауза из параметров. "
        "Можно подставить число, например 1, или выражение, например 3*L + 3.\n"
        "Для первого ввода по очереди укажи start + rank - 1. Пауза конкретного входа имеет приоритет."
    )
    notes = QLabel("\n".join((variables, precision_note) if precision_only else (variables, arrivals, precision_note)))
    notes.setTextFormat(Qt.PlainText)
    notes.setWordWrap(True)
    form.addRow(notes)
    preview = QLabel()
    preview.setTextFormat(Qt.PlainText)
    preview.setWordWrap(True)
    form.addRow(preview)

    def restore_defaults() -> None:
        for key, edit in fields.items():
            edit.setText(defaults[key])

    restore_button = QPushButton("Восстановить формулы по умолчанию")
    restore_button.clicked.connect(restore_defaults)
    default_layout.addRow(restore_button)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)

    def read_formulas() -> FormulaSettings:
        settings = current.as_dict()
        settings.update({key: edit.text().strip() for key, edit in fields.items()})
        return FormulaSettings(**settings)

    def update_preview() -> None:
        ok = buttons.button(QDialogButtonBox.Ok)
        try:
            formula = read_formulas()
        except ValueError as exc:
            preview.setText(str(exc))
            ok.setEnabled(False)
        else:
            samples = ", ".join(str(formula.random_precision(values, f"preview:{i}")) for i in range(4))
            example = f"Вход №{values['i']}. Примеры q: {samples}."
            if not precision_only:
                example += f" Первый такт: {formula.first_tick(values)}. Пауза: {formula.pause_ticks(values)}."
            preview.setText(example)
            ok.setEnabled(True)

    for edit in fields.values():
        edit.textChanged.connect(update_preview)
    update_preview()
    return read_formulas() if dialog.exec() == QDialog.Accepted else None
