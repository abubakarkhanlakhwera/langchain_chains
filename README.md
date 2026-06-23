# LangChain Chains

Focused LangChain examples for prompt orchestration, message handling, output parsing, and structured LLM workflows.

## Overview

Modern LLM apps need more than a single prompt. They need reliable prompt templates, model wrappers, message history, structured output, parsers, and safe environment configuration. This repository is an AI engineering lab for those building blocks.

## What This Shows

- Prompt template experiments
- Message and chat-model workflows
- Chain composition
- Output parsers
- Structured output examples
- Provider integrations for OpenAI, Anthropic, Google Gemini, Hugging Face, and local experimentation

## Repository Structure

```text
chains/                 Chain composition examples
langchain_models/       Model wrapper experiments
messages/               Message and chat-flow examples
output_parser/          Parser examples
prompts/                Prompt template examples
with_structure_output/  Structured output workflows
```

## Tech Stack

- Python
- LangChain and LangChain Core
- OpenAI, Anthropic, Gemini, and Hugging Face integrations
- Streamlit for simple interactive demos
- python-dotenv for local configuration

## Environment Variables

Copy the example file and fill only the providers you plan to use.

```bash
cp .env.example .env
```

```text
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
GOOGLE_API_KEY=
HUGGINGFACEHUB_API_TOKEN=
```

Never commit real API keys.

## Getting Started

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run individual examples from their folders after configuring the relevant provider key.

## Roadmap

- Add a table of examples with command, provider, and concept covered
- Add sample inputs and outputs for each workflow
- Add tests for parsers and structured output schemas
- Add a small Streamlit demo that ties multiple examples together
- Document cost and safety notes for provider-backed examples

## Author

Muhammad AbuBakar Siddique
Portfolio: [abees.me](https://abees.me)
