# static analysis: ignore
import sys

from .error_code import ErrorCode
from .test_name_check_visitor import TestNameCheckVisitorBase
from .test_node_visitor import assert_passes, skip_before
from .value import KnownValue, assert_is_value


class TestImport(TestNameCheckVisitorBase):
    @skip_before((3, 15))
    def test_lazy_import(self):
        self.assert_passes(
            """
            from typing import assert_type
            lazy import math

            def root(x: float) -> None:
                assert_type(math.sqrt(x), float)
                math.missing  # E: undefined_attribute
            """,
            run_in_both_module_modes=True,
        )

    @skip_before((3, 15))
    def test_missing_lazy_submodule(self):
        self.assert_passes("""
            lazy import pycroscope.missing_module  # E: import_failed
            lazy import pycroscope.missing_module as missing  # E: import_failed
            """)

    @skip_before((3, 15))
    def test_lazy_windows_events(self):
        if sys.platform == "win32":
            self.assert_passes("lazy import asyncio.windows_events")
        else:
            self.assert_passes("""
                lazy import asyncio.windows_events  # E: import_failed
                lazy import asyncio.windows_events as events  # E: import_failed
                """)

    @skip_before((3, 15))
    def test_lazy_dotted_import(self):
        self.assert_passes(
            """
            from typing import assert_type
            lazy import urllib.parse
            lazy import urllib.parse as parser

            def quote(text: str) -> None:
                assert_type(urllib.parse.quote(text), str)
                assert_type(parser.quote(text), str)
            """,
            run_in_both_module_modes=True,
        )

    @skip_before((3, 15))
    def test_lazy_modules(self):
        self.assert_passes(
            """
            from typing import assert_type
            __lazy_modules__ = ["math"]
            import math as m

            def root(x: float) -> None:
                assert_type(m.sqrt(x), float)
                m.missing  # E: undefined_attribute
            """,
            run_in_both_module_modes=True,
        )

    @assert_passes(run_in_both_module_modes=True)
    def test_dead_proxy_global(self):
        import gc
        import weakref
        from types import ModuleType

        dead = weakref.proxy(ModuleType("target"))
        gc.collect()

    @assert_passes()
    def test_import(self):
        import pycroscope as P

        def capybara() -> None:
            import pycroscope
            import pycroscope as py
            import pycroscope.extensions as E

            assert_is_value(pycroscope, KnownValue(P))
            assert_is_value(py, KnownValue(P))
            assert_is_value(E, KnownValue(P.extensions))

    @assert_passes()
    def test_import_from(self):
        def capybara():
            import pycroscope as P

            def capybara():
                from pycroscope import extensions
                from pycroscope.extensions import assert_error

                assert_is_value(extensions, KnownValue(P.extensions))
                assert_is_value(assert_error, KnownValue(P.extensions.assert_error))

    @assert_passes()
    def test_import_from_missing_name(self):
        def capybara():
            from pycroscope import definitely_missing_name  # E: import_failed

            print(definitely_missing_name)

    def test_import_star_from_missing_module(self):
        self.assert_passes(
            """
            if False:
                from definitely_missing_pycroscope_module import *  # E: invalid_import
            """,
            allow_import_failures=True,
        )

    def test_import_star(self):
        self.assert_passes("""
            import pycroscope as P

            if False:
                from pycroscope import *

                assert_is_value(extensions, KnownValue(P.extensions))
                not_a_name  # E: undefined_name
            """)

    @assert_passes(settings={ErrorCode.private_import: True})
    def test_private_from_import(self):
        def capybara():
            from pycroscope.safe import _MISSING  # E: private_import

            print(_MISSING)

    @assert_passes(settings={ErrorCode.private_import: True})
    def test_private_module_attribute(self):
        def capybara():
            import pycroscope.safe

            print(pycroscope.safe._MISSING)  # E: private_import

    @assert_passes()
    def test_private_import_disabled_by_default(self):
        def capybara():
            from pycroscope.safe import _MISSING

            print(_MISSING)


class TestDisallowedImport(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_module_attributes(self):
        import email
        import email as mail
        import getopt  # E: disallowed_import

        print(email.message_from_string)  # E: disallowed_import
        print(mail.message_from_bytes, getopt.GetoptError)

        def capybara():
            alias = mail
            print(alias.message_from_string)  # E: disallowed_import
            print(alias.message_from_bytes)

    @assert_passes()
    def test_top_level(self):
        import getopt  # E: disallowed_import
        import xml.etree.ElementTree  # E: disallowed_import
        from getopt import GetoptError  # E: disallowed_import

        print(getopt, GetoptError, xml)  # shut up flake8

        def capybara():
            import getopt  # E: disallowed_import
            import xml.etree.ElementTree  # E: disallowed_import
            from getopt import GetoptError  # E: disallowed_import

            print(getopt, GetoptError, xml)

    @assert_passes()
    def test_nested(self):
        import email.base64mime  # ok
        import email.quoprimime  # E: disallowed_import
        from email.quoprimime import unquote  # E: disallowed_import
        from xml.etree import ElementTree  # E: disallowed_import

        print(email.quoprimime)  # E: disallowed_import
        print(email, unquote, ElementTree)

        def capybara():
            import email.base64mime  # ok
            import email.quoprimime  # E: disallowed_import
            from email.quoprimime import unquote  # E: disallowed_import
            from xml.etree import ElementTree  # E: disallowed_import

            print(email, unquote, ElementTree)

    @assert_passes()
    def test_import_from(self):
        from email import base64mime, quoprimime  # ok  # E: disallowed_import

        print(quoprimime, base64mime)

        def capybara():
            from email import base64mime, quoprimime  # ok  # E: disallowed_import

            print(quoprimime, base64mime)
