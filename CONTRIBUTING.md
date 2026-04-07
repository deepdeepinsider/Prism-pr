# Contributing to Prism

Thank you for your interest in contributing!

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/your-username/prism.git`
3. Install dependencies: `pip install -e ".[dev]"`
4. Create a feature branch: `git checkout -b feat/your-feature`

## Development Setup

```bash
# Install all dependencies including dev tools
pip install -e ".[dev]"

# Copy environment config
cp .env.example .env

# Run tests to verify setup
pytest tests/ -v
```

## Running Tests

```bash
# All tests
pytest tests/ -v

# Unit tests only (no server required)
pytest tests/ --ignore=tests/test_e2e -v

# With coverage report
pytest tests/ --cov=prism --cov-report=html
```

## Code Style

- Follow PEP 8
- Keep functions focused and small
- Write tests for all new functionality
- Maintain test count (currently 95 passing)

## Submitting Changes

1. Ensure all tests pass: `pytest tests/ -v`
2. Update `README.md` if you added new features
3. Open a Pull Request with a clear description of changes

## Reporting Issues

Use [GitHub Issues](https://github.com/your-username/prism/issues) to report bugs or request features.

Please include:
- Python version
- Steps to reproduce
- Expected vs actual behavior
- Error messages / stack traces
