"""CPU test harness.

This file exists so `tests` is a *regular* package rather than a namespace package.
Without it, `python -m tests.e2e_cpu` resolves locally but fails on Colab: a namespace
package loses to any regular `tests` package found later on sys.path, and Colab's
site-packages has one.
"""
