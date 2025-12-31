# Contributing to FaceVault

Thank you for considering contributing to FaceVault! This document outlines the process for contributing to this project.

## Code of Conduct

By participating in this project, you agree to maintain a respectful and inclusive environment for everyone.

## How to Contribute

### Reporting Bugs

1. Check if the bug has already been reported in the Issues section
2. If not, create a new issue with:
   - A clear, descriptive title
   - Steps to reproduce the bug
   - Expected vs actual behavior
   - Your environment (OS, Python version, etc.)
   - Any relevant logs or screenshots

### Suggesting Features

1. Check existing issues for similar suggestions
2. Create a new issue with the "enhancement" label
3. Describe the feature and its use case
4. Explain why it would be valuable

### Pull Requests

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes following our coding standards
4. Write/update tests as needed
5. Update documentation if needed
6. Commit with clear messages: `git commit -m "Add: description"`
7. Push to your fork: `git push origin feature/your-feature`
8. Create a Pull Request

## Development Setup

```bash
# Clone your fork
git clone https://github.com/feraandrei1/face-vault.git
cd face-vault

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/
```

## Coding Standards

- Follow PEP 8 style guide
- Use type hints
- Write docstrings for all public functions
- Keep functions focused and small
- Write unit tests for new features

## Commit Message Format

```
Type: Short description

Longer description if needed.

Fixes #123
```

Types: Add, Fix, Update, Remove, Refactor, Docs, Test

## Questions?

Feel free to open an issue with the "question" label.
