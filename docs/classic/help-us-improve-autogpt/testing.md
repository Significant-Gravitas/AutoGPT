# Running Tests

To run all tests, use the following command in the `classic` folder:

```shell
pytest
```

If `pytest` is not found:

```shell
python -m pytest
```

### Running specific test suites

- To run without integration tests:

```shell
pytest -m "not integration"
```

- To run without *slow* integration tests:

```shell
pytest -m "not slow"
```

- To run tests and see coverage:

```shell
pytest --cov=autogpt -m "not integration and not slow"
```

## Running the linter

This project uses [flake8](https://flake8.pycqa.org/en/latest/) for linting.
We currently use the default rules with a maximum line length of 88, ignoring `E203` (see `classic/.flake8`).
See the [flake8 rules](https://www.flake8rules.com/) for more information.

To run the linter:

```shell
flake8 .
```

Or:

```shell
python -m flake8 .
```
