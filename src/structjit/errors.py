"""Errors shared by the Python and LLVM codecs."""


class DecodeError(ValueError):
    pass


class EncodeError(ValueError):
    pass
