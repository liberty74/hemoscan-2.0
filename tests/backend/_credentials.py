"""Shared test credentials. A module with its own name: `from conftest import ...`
breaks as soon as another test folder with its own conftest.py is collected
in the same run (tests/edge)."""

TEST_PASSWORD = "correct-horse-battery-staple"
