"""Import only verified companion source, never a pre-existing bytecode cache."""

from importlib.machinery import SourceFileLoader
from types import CodeType


class VerifiedSource(SourceFileLoader):
    """Use the checked bytes, not a second disk read or a local bytecode cache."""

    def __init__(self, name: str, path: str, source: bytes):
        super().__init__(name, path)
        self.source = source

    def get_code(self, fullname: str) -> CodeType:
        return compile(
            self.source, self.get_filename(fullname), "exec", dont_inherit=True
        )
