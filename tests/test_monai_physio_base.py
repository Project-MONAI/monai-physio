"""Tests for MONAIPhysioBase progress reporting and caller-attached log handlers."""

import logging

import pytest

from monai_physio.monai_physio_base import MONAIPhysioBase


class _Recorder:
    """Callback that records every (fraction, message) pair it receives."""

    def __init__(self) -> None:
        self.calls: list[tuple[float, str]] = []

    def __call__(self, fraction: float, message: str) -> None:
        self.calls.append((fraction, message))

    @property
    def fractions(self) -> list[float]:
        """The fractions received, in order."""
        return [fraction for fraction, _ in self.calls]

    @property
    def messages(self) -> list[str]:
        """The messages received, in order."""
        return [message for _, message in self.calls]


@pytest.fixture
def recorder() -> _Recorder:
    recorder = _Recorder()
    MONAIPhysioBase.set_progress_callback(recorder)
    return recorder


def test_without_callback_nothing_is_reported() -> None:
    obj = MONAIPhysioBase(class_name="ProgressTest")
    obj._report_progress(0.5, "ignored")
    obj.log_progress(1, 2, log=False)


def test_report_clamps_and_never_decreases(recorder: _Recorder) -> None:
    obj = MONAIPhysioBase(class_name="ProgressTest")
    for fraction in (-0.2, 0.3, 0.1, 0.6, 1.4):
        obj._report_progress(fraction, "step")
    assert recorder.fractions == [0.0, 0.3, 0.3, 0.6, 1.0]


def test_range_maps_and_prefixes(recorder: _Recorder) -> None:
    obj = MONAIPhysioBase(class_name="ProgressTest")
    with obj._progress_range(0.2, 0.6, "ICP"):
        obj._report_progress(0.0, "start")
        obj._report_progress(0.5, "half")
        obj._report_progress(1.0, "done")
    obj._report_progress(0.7, "after")
    assert recorder.fractions == pytest.approx([0.2, 0.4, 0.6, 0.7])
    assert recorder.messages == ["ICP: start", "ICP: half", "ICP: done", "after"]


def test_skipped_range_is_jumped_over(recorder: _Recorder) -> None:
    """Ranges are fixed; a step that does not run leaves a gap, not a rescale."""
    obj = MONAIPhysioBase(class_name="ProgressTest")
    with obj._progress_range(0.0, 0.5, "first"):
        obj._report_progress(1.0, "done")
    # A disabled step would own 0.5-0.8.
    with obj._progress_range(0.8, 1.0, "last"):
        obj._report_progress(0.5, "half")
    assert recorder.fractions == pytest.approx([0.5, 0.9])


def test_another_object_reports_into_the_enclosing_range(recorder: _Recorder) -> None:
    """A registrar run inside a workflow's range needs no plumbing."""
    workflow = MONAIPhysioBase(class_name="Workflow")
    registrar = MONAIPhysioBase(class_name="Registrar")
    with (
        workflow._progress_range(0.2, 0.6, "Fit"),
        workflow._progress_range(0.5, 1.0, "PCA"),
    ):
        registrar._start_progress("starting")
        registrar.log_progress(50, 100, "iteration", log=False)
    assert recorder.fractions == pytest.approx([0.4, 0.5])
    assert recorder.messages == ["Fit: PCA: starting", "Fit: PCA: iteration: 50/100"]


def test_a_new_run_starts_again_at_zero(recorder: _Recorder) -> None:
    obj = MONAIPhysioBase(class_name="ProgressTest")
    for _ in range(2):
        obj._start_progress("start")
        obj._report_progress(1.0, "done")
    assert recorder.fractions == [0.0, 1.0, 0.0, 1.0]


def test_log_progress_logs_unless_told_not_to(
    recorder: _Recorder, fresh_logger: logging.Logger
) -> None:
    collector = _Collect()
    fresh_logger.addHandler(collector)
    obj = MONAIPhysioBase(class_name="ProgressTest")
    obj.log_progress(1, 4, "Frames")
    obj.log_progress(2, 4, "Frames", log=False)
    assert recorder.calls == [(0.25, "Frames: 1/4"), (0.5, "Frames: 2/4")]
    assert collector.messages == ["ProgressTest Frames: 1/4 (25.0%)"]


class _Collect(logging.Handler):
    """Handler that records the formatted message of every record it handles."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def fresh_logger(monkeypatch: pytest.MonkeyPatch) -> logging.Logger:
    """The MONAIPhysio logger, uninitialized, restored after the test."""
    logger = logging.getLogger("MONAIPhysio")
    monkeypatch.setattr(MONAIPhysioBase, "_logger_initialized", False)
    monkeypatch.setattr(
        MONAIPhysioBase, "_shared_logger", MONAIPhysioBase._shared_logger
    )
    monkeypatch.setattr(MONAIPhysioBase, "_class_filter", MONAIPhysioBase._class_filter)
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "filters", [])
    monkeypatch.setattr(logger, "propagate", logger.propagate)
    # Logger caches isEnabledFor() results per level; restore that cache with
    # the level so later tests do not see the level set here.
    monkeypatch.setattr(logger, "level", logger.level)
    monkeypatch.setattr(logger, "_cache", {})
    return logger


def test_each_object_logs_at_its_own_level(fresh_logger: logging.Logger) -> None:
    """A quiet object does not silence a chatty one created after it."""
    collector = _Collect()
    fresh_logger.addHandler(collector)
    quiet = MONAIPhysioBase(class_name="Quiet", log_level=logging.WARNING)
    chatty = MONAIPhysioBase(class_name="Chatty", log_level="INFO")
    quiet.log_info("dropped")
    quiet.log_warning("kept")
    chatty.log_info("also kept")
    chatty.log_debug("dropped")
    assert collector.messages == ["Quiet kept", "Chatty also kept"]


def test_set_log_level_raises_a_floor_for_every_object(
    fresh_logger: logging.Logger,
) -> None:
    collector = _Collect()
    fresh_logger.addHandler(collector)
    obj = MONAIPhysioBase(class_name="Obj", log_level=logging.INFO)
    MONAIPhysioBase.set_log_level(logging.WARNING)
    obj.log_info("dropped")
    obj.log_warning("kept")
    MONAIPhysioBase.set_log_level(logging.DEBUG)
    obj.log_debug("still below the object's own level")
    assert collector.messages == ["Obj kept"]


def test_host_logging_receives_messages_once(
    fresh_logger: logging.Logger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With root handlers configured, messages go there and nowhere else."""
    host = _Collect()
    monkeypatch.setattr(logging.getLogger(), "handlers", [host])
    MONAIPhysioBase(class_name="Obj").log_info("to the host")
    assert fresh_logger.propagate
    assert fresh_logger.handlers == []
    assert host.messages == ["Obj to the host"]


def test_bare_python_gets_one_console_handler(
    fresh_logger: logging.Logger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without root handlers, MONAI Physio prints to the console itself."""
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    MONAIPhysioBase(class_name="Obj")
    MONAIPhysioBase(class_name="Other")
    assert not fresh_logger.propagate
    assert [type(handler) for handler in fresh_logger.handlers] == [
        logging.StreamHandler
    ]


def test_class_filter_applies_to_host_handlers(
    fresh_logger: logging.Logger, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Collect()
    monkeypatch.setattr(logging.getLogger(), "handlers", [host])
    shown = MONAIPhysioBase(class_name="Shown")
    hidden = MONAIPhysioBase(class_name="Hidden")
    MONAIPhysioBase.set_log_classes(["Shown"])
    try:
        shown.log_info("kept")
        hidden.log_info("dropped")
    finally:
        MONAIPhysioBase.set_log_all_classes()
    assert host.messages == ["Shown kept"]


def test_caller_handler_survives_logger_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A handler attached before the first MONAI Physio object is kept."""
    logger = logging.getLogger("MONAIPhysio")
    monkeypatch.setattr(MONAIPhysioBase, "_logger_initialized", False)
    monkeypatch.setattr(MONAIPhysioBase, "_class_filter", MONAIPhysioBase._class_filter)
    monkeypatch.setattr(logger, "handlers", list(logger.handlers))
    # Logger caches isEnabledFor() results per level; restore that cache with
    # the level so later tests do not see the level set here.
    monkeypatch.setattr(logger, "level", logger.level)
    monkeypatch.setattr(logger, "_cache", {})

    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    caller_handler = _Collect(level=logging.DEBUG)
    logger.addHandler(caller_handler)

    obj = MONAIPhysioBase(class_name="ProgressTest")
    MONAIPhysioBase.set_log_level(logging.INFO)
    obj.log_info("stage %.3f -> %s", 0.1, "file.vtp")

    assert caller_handler in logger.handlers
    assert caller_handler.level == logging.DEBUG
    assert [record.getMessage() for record in records] == [
        "ProgressTest stage 0.100 -> file.vtp"
    ]


def test_converter_honors_its_own_level(fresh_logger: logging.Logger) -> None:
    """ConvertVTKToUSD logs through the per-object level, not the raw logger."""
    import pyvista as pv

    from monai_physio import ConvertVTKToUSD

    collector = _Collect()
    fresh_logger.addHandler(collector)
    ConvertVTKToUSD("quiet", [pv.Sphere()], log_level=logging.CRITICAL)
    assert collector.messages == []
    ConvertVTKToUSD("chatty", [pv.Sphere()], log_level=logging.INFO)
    assert any("Initialized converter" in m for m in collector.messages)


def test_initialization_removes_a_class_filter_from_before_a_reload(
    fresh_logger: logging.Logger,
) -> None:
    """A filter of an earlier ClassNameFilter class object is still replaced."""

    class ClassNameFilter(logging.Filter):  # what a module reload leaves behind
        def filter(self, record: logging.LogRecord) -> bool:
            return False

    fresh_logger.addFilter(ClassNameFilter())
    collector = _Collect()
    fresh_logger.addHandler(collector)
    MONAIPhysioBase(class_name="Obj").log_info("kept")
    assert collector.messages == ["Obj kept"]
