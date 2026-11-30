# Model-specific LiteLLM client types

`stratflow` routes **every** chat completion through `litellm.completion()`. The model/provider chooses the transport and credentials; **the client type** chooses how this application manages LLM requests. It does not change the underlying provider SDK.

## Three client types

| `client_type` | Python implementation | Behaviour | Typical use |
|---|---|---|---|
| `standard` | `LLMClient` | One direct completion for each caller request. **No `stratflow`-imposed call count cap or pacing**. Still enforces a per-request context character limit. | Ollama or contexts that fit one call |
| `batched` | `BatchedLLMClient` | Splits large evidence into segments and merges the responses using map/reduce. May make **more** API calls. | Long context on a model with appropriate quota |
| `budgeted` | `BudgetedLLMClient` | One call when evidence fits. Otherwise only a bounded map/reduce; caps calls, spaces requests, handles bounded HTTP 429 retries. | Hosted models with usage budgets |

`single` remains a backward-compatible alias for `standard` in older CLI commands/notebooks. Do not confuse **standard** with an unlimited provider allowance or infinite context window: it means **no app-imposed call budget**. The remote model may still reject requests due to context window, billing/usage limits, safety rules, rate limits, or authentication.

## Default configuration: `config/base.yaml`

```yaml
llm:
  provider: ollama
  model: ollama_chat/llama3.2
  mode: standard
  default_mode: standard
  model_profiles:
    ollama:
      ollama_chat/llama3.2:
        client_type: standard
    deepseek:
      deepseek/deepseek-chat:
        client_type: budgeted
        budget_max_calls: 5
        budget_min_interval_seconds: 3
    github:
      github_copilot/gpt-5.2:
        client_type: budgeted
    github_proxied:
      github_copilot/gpt-5.2:
        client_type: budgeted
```

Each entry is addressed by **provider + exact LiteLLM model ID** (GitHub direct and proxied can use the same model ID but different types). In addition to `client_type`, a model entry may override `timeout`, `max_tokens`, `max_context_chars`, `batch_context_chars`, `budget_max_calls`, `budget_max_segments`, `budget_min_interval_seconds`, `budget_max_retries`, and `budget_max_retry_wait_seconds`.

No API tokens may be included. Keep `DEEPSEEK_TOKEN`, `GITHUB_TOKEN`, etc. in `~/stratflow/.env` or supply them as temporary UI/CLI request overrides.

## Environment overrides

`load_app_config(profile=...)` recursively merges:

**`base.yaml` → `dev.yaml`, `data.yaml`, `uat.yaml`, or `prod.yaml` → optional `--config` YAML → selected CLI/UI overrides**.

Example `config/data.yaml`:

```yaml
llm:
  model_profiles:
    ollama:
      ollama_chat/llama3.2:
        client_type: batched
    deepseek:
      deepseek/deepseek-chat:
        budget_max_calls: 3
```

Only these entries change; all other model definitions continue to inherit from `base.yaml`. Explicit YAML `--config` overrides follow the same shape. The `data` environment is now supported alongside the existing `uat` profile.

If the model ID is not registered, the selected model uses `default_mode: standard`. The explicit `--llm-client` flag or the Data Insights UI client selector overrides a model profile for that request.

## CLI

```bash
# Profile-based automatic selection (Ollama: standard in dev, batched in data)
stratflow --profile dev --ask "Summarise current observations"
stratflow --profile data --ask "Summarise current observations"

# A hosted model: client from model_profiles, credential from ~/.env
stratflow --profile prod --provider deepseek --llm-model deepseek/deepseek-chat --ask "Explain these risks"

# Force standard, with no application-imposed call cap
stratflow --profile data --provider deepseek --llm-model deepseek/deepseek-chat \
  --llm-client standard --ask "Explain this report"
```

In Python:

```python
from stratflow.config import load_app_config
from stratflow.clients import configure_llm, create_llm_client, LLMRequest

config = load_app_config(profile="prod")
settings = configure_llm(config.llm, provider="github")
print(settings.mode, settings.budget_max_calls)
client = create_llm_client(settings)
answer = client.request(LLMRequest(prompt="Summarise the retrieved evidence"))
```

UI selections and CLI options are request-scoped; the original YAML settings stay unchanged. Other workflows (Data Insights, ReAct, anomaly explanations, time-series context) share the same factory. Embeddings use the separate LiteLLM embedding factory.

## Notes on limits and security

- Budgeted pacing is process-local. For distributed application workers use a shared limiter and centralised quota accounting.
- `budget_max_calls` counts attempted provider completions, including a small number of retries and map/reduce calls; it is not a token quota guarantee.
- Never use multiple identities, excessive retries or concurrent batch requests to circumvent a provider's usage restrictions.
- Changing a model may change which modes and numerical limits apply. Inspect the effective config before running long jobs.
