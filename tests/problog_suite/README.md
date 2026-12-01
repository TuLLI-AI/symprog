# ProbLog compatibility suite

Programs used by `tests/test_problog_suite.py` to measure how much of ProbLog plp covers.
Each file states its expected answers in a `%Expected outcome:` comment block.

## Sources

- `problog/`: ProbLog's system-test programs
  (https://github.com/ML-KULeuven/problog, `test/*.pl`), Apache License 2.0.
- `regress/`: regression programs from tddlog
  (https://github.com/Tractables/tddlog, `tests/regress/`), Apache License 2.0.
  Only the programs with an `%Expected outcome:` block are included.

Both sets were copied from tddlog at commit `b339751f1d471dea4a5378e79b4cc5d428a686c7`.
That repository also collected the `problog/` files from ProbLog. The files are unchanged.

## Running

    pytest tests/test_problog_suite.py           # pass / skip (unsupported) / xfail (known bug)
    python -m tests.problog_suite.report         # markdown coverage table

Programs are translated to plp by `tests/problog_translate.py`. The translator maps
syntax only, plus a few desugarings that it records, and it raises `Unsupported`,
naming the feature, for anything plp cannot express.
