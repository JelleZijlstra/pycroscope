import pickle

from .asynq_checker import NonAsynqModules
from .error_code import ErrorCode
from .options import ConfigOption, Options
from .signature import MaximumPositionalArgs


def test_module_overrides() -> None:
    code = ErrorCode.undefined_attribute
    option = ConfigOption.registry[code.name]
    options = Options.from_option_list(
        [
            MaximumPositionalArgs(3),
            MaximumPositionalArgs(5, applicable_to=("pkg",)),
            option(True),
            option(False, applicable_to=("pkg",)),
        ]
    )
    child = options.for_module(("pkg", "child"))
    for _ in range(2):
        assert options.get_value_for(MaximumPositionalArgs) == 3
        assert child.get_value_for(MaximumPositionalArgs) == 5
        assert options.is_error_code_enabled(code)
        assert not child.is_error_code_enabled(code)


def test_concatenated_option_returns_fresh_lists() -> None:
    options = Options.from_option_list([NonAsynqModules(["pkg"])])
    first = options.get_value_for(NonAsynqModules)
    assert isinstance(first, list)
    assert "pkg" in first
    expected = first.copy()
    first.clear()
    second = options.get_value_for(NonAsynqModules)
    assert second == expected
    assert isinstance(second, list)
    second.clear()
    assert options.get_value_for(NonAsynqModules) == expected


def test_lookup_preserves_equality_and_pickling() -> None:
    options = Options.from_option_list()
    code = ErrorCode.undefined_attribute
    enabled = options.is_error_code_enabled(code)
    assert options == Options.from_option_list()
    restored = pickle.loads(pickle.dumps(options))
    assert restored.is_error_code_enabled(code) == enabled
