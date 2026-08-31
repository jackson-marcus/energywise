"""IPMVP Option C measurement & verification.

Given a building's meter history and the hour a change was made, fit a
weather-normalized baseline on the period before it, predict what the building
would have consumed under the reporting period's actual weather, and compare.
The pipeline is built to refuse: two of its six stages are gates that halt the
run when the data cannot support a savings figure, and the report says which
stage refused and why rather than quoting a number anyway.

Entry point: `energywise.pipeline.executor.SavingsVerifier`.
"""
