"""

pycroscope is a package for Python static analysis.

"""

# ignore unused import errors
# flake8: noqa

from .find_unused import used as used
from .value import (
    assert_is_value as assert_is_value,
    dump_value as dump_value,
    get_mro as get_mro,
)

# Resolve value before binding lazy submodule imports on the package. Otherwise
# dataclasses can follow a qualified annotation into signature while value is
# still initializing.
used(assert_is_value)

from . import (
    analysis_lib,
    annotated_types,
    annotations,
    arg_spec,
    ast_annotator,
    asynq_checker,
    boolability,
    checker,
    error_code,
    extensions,
    find_unused,
    functions,
    implementation,
    input_sig,
    name_check_visitor,
    node_visitor,
    options,
    patma,
    predicates,
    reexport,
    relations,
    safe,
    runtime,
    shared_options,
    signature,
    stacked_scopes,
    suggested_type,
    tests,
    type_object,
    type_object_builder,
    type_params,
    typeshed,
    typevar,
    value,
    regex_check,
    yield_checker,
)

# Load modules that register options even when imports are lazy.
used(arg_spec)
used(asynq_checker)

# Exposed as APIs
used(ast_annotator)
used(dump_value)
used(get_mro)
used(extensions.LiteralOnly)
used(extensions.NoAny)
used(extensions.overload)
used(extensions.evaluated)
used(extensions.is_provided)
used(extensions.is_keyword)
used(extensions.is_positional)
used(extensions.is_of_type)
used(extensions.show_error)
used(extensions.has_extra_keys)
used(extensions.EnumName)
used(extensions.ValidRegex)
used(value.UNRESOLVED_VALUE)  # keeping it around for now just in case
used(reexport)
used(patma)
used(checker)
used(suggested_type)
used(options)
used(shared_options)
used(functions)
used(predicates)
used(typevar)
used(annotated_types)
used(runtime)
used(input_sig)
used(relations)
used(type_params)
