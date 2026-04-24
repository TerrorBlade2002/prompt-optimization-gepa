# Prompt Optimization with DSPy and GEPA

This repository contains a prompt-optimization workflow for a Retell verification agent. It includes:

- a DSPy-based prototype optimizer in the repository root
- a GEPA-based dataset and prompt optimization workflow in [gepa/README.md](gepa/README.md)
- curated training examples, evaluation helpers, and exported prompt artifacts

## Repository layout

| Path | Purpose |
|------|---------|
| [optimizer.py](optimizer.py) | Root DSPy optimization script for prompt export experiments |
| [signatures.py](signatures.py) | DSPy signature definitions for intent, transition, and response generation |
| [training_data.py](training_data.py) | Curated training and validation examples covering edge cases |
| [test_edge_cases.py](test_edge_cases.py) | Lightweight logic checks for intent-to-transition behavior |
| [optimized_retell_prompt.md](optimized_retell_prompt.md) | Exported prompt artifact |
| [gepa/README.md](gepa/README.md) | Detailed guide for the GEPA workflow |
| [gepa/schema.json](gepa/schema.json) | JSON schema reference for examples |
| [gepa/rubric.py](gepa/rubric.py) | Evaluation rubric and intent mappings |
| [gepa/generate_synthetic.py](gepa/generate_synthetic.py) | Synthetic example generation and validation |
| [gepa/run_gepa.py](gepa/run_gepa.py) | GEPA optimization runner and prompt exporter |
| [gepa/examples_human.json](gepa/examples_human.json) | Human-authored training examples |

## What the project optimizes

The workflows in this repo are designed to improve classification and routing for verification calls, especially around:

- DNC requests overriding all lower-priority intents
- weak vs. clear identity confirmation
- third-party routing vs. wrong-number handling
- busy-state rebuttals and callback flow
- interruption-heavy and compound utterances
- consistent log status and transition mapping

## Quick start

### 1. Install dependencies

Create a Python environment and install the required packages:

```bash
pip install dspy anthropic openai
```

### 2. Run the root logic checks

```bash
python test_edge_cases.py
```

### 3. Run the DSPy prototype

Dry run:

```bash
python optimizer.py --dry-run
```

With Anthropic:

```bash
python optimizer.py --provider anthropic
```

With OpenAI:

```bash
python optimizer.py --provider openai --model gpt-4o-mini
```

### 4. Run the GEPA workflow

See the full guide in [gepa/README.md](gepa/README.md). Typical flow:

```bash
cd gepa
python generate_synthetic.py --validate-only
python run_gepa.py --dry-run
```

## Outputs

Typical generated artifacts include:

- prompt exports for Retell
- compiled optimization artifacts
- validated human and synthetic example sets

Generated files and environment secrets are excluded through [.gitignore](.gitignore).

## Notes

- The GEPA workflow under [gepa/](gepa/) is the most fully documented part of this repository.
- Keep API keys in environment variables or local `.env` files that are not committed.
- Review exported prompts before using them in production call flows.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
