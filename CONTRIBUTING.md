# Contributing to Financial Research & Strategy Agent

First off, thank you for considering contributing! It’s people like you who make open-source such a great place to learn, inspire, and create.

This is project was created for fun and I am considering upgrading and maintaining it in near future and adding more capabilites to improve the suggestions made by the financial agent.

This is supposed to be highly modular so you can swap parts.

To maintain the high standards of this project, please follow these guidelines.

## **Development Workflow**

We use **uv** for dependency management and environment orchestration.

1. **Fork the repo** and create your branch from `main`.
2. **Install dependencies**:
```bash
uv sync

```


3. **Ensure your Python version** matches the project spec (3.12).

## **Coding Standards**

To keep the codebase maintainable, we adhere to the following:

* **Documentation**: Every new function or class **must** include a NumPy-style docstring.
* **Type Hinting**: All function signatures must use explicit Python type hints.
* **Linting**: We use `ruff` for linting and formatting. Please run it before submitting:
```bash
uv run ruff check .
uv run ruff format .

```



## **Pull Request Process**

1. **Update Documentation**: If you change how a tool works or add a new one, update the README and relevant docstrings.
2. **Test Your Changes**: If you add a new tool to the `tool_registry.py`, ensure it handles API errors gracefully (returning a string error rather than crashing the graph).
3. **Submit the PR**: Provide a clear description of the problem you are solving or the feature you are adding.

## **Code of Conduct**

Be respectful. This project is a place for learning and collaboration. We follow standard open-source etiquette—be kind to your fellow contributors.

---

