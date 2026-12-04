# Package

# mirror of neat/__init__.py::__version__ - nimble requires a literal, keep in sync with `just bump <version>`
version = "0.0.18"
author        = "lucidrains"
description   = "neat"
license       = "MIT"

# Dependencies

requires "nim >= 2.2.10"
requires "nimpy >= 0.2.1"
requires "malebolgia >= 1.3.2"
requires "jsony >= 1.1.5"

# Tests

task test, "Run unit tests":
  exec "nim c -r tests/nim_test_neat.nim"
