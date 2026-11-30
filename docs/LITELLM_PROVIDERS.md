# Single LiteLLM client for all providers

All LLM clients (`LLMClient`, `BatchedLLMClient`, `BudgetedLLMClient`)
use the same `litellm.completion()` call via `create_llm_client(settings)`.
No GitHub SDK is required. Embeddings use `litellm.embedding()`.

## Authentication

Configure `~/stratflow/.env` (never commit real credentials):

```dotenv
DEEPSEEK_TOKEN=...
# For GitHub Copilot only: valid Copilot OAuth access token, not an ordinary PAT
GITHUB_TOKEN=...
STRATFLOW_PX_LOCAL_URL=http://127.0.0.1:3128
STRATFLOW_PX_UPSTREAM_PROXY=proxy.example.com:8080
STRATFLOW_PX_AUTO_START=false
```

For GitHub, the recommended option is to omit `GITHUB_TOKEN` and run
LiteLLM's OAuth device sign-in once in a foreground terminal:

```bash
python -c "from litellm.llms.github_copilot.authenticator import Authenticator; Authenticator().get_access_token()"
```

Use `provider=github, model=github_copilot/gpt-5.2` for a direct connection
or `provider=github_proxied` for the same model via local Px.
Model availability depends on your GitHub Copilot entitlement.

The UI token override is session scoped. If a Copilot OAuth token is provided,
`stratflow` stages it as an owner-only temporary file for LiteLLM's authenticator
then deletes the temporary directory after the request. Passwords, OAuth
credentials and request text are not emitted in trace logs.

**Caveat:** per-request environment switches are process-global and serialised,
so multiple concurrent users with different credentials should use separate
worker processes or a managed LiteLLM gateway with isolation.

## Python example

```python
from stratflow.clients import LLMRequest, create_llm_client, configure_llm
from stratflow.config import LLMSettings
settings = configure_llm(LLMSettings(), provider="deepseek")
result = create_llm_client(settings).request(LLMRequest("Summarise market risk"))
print(result.text)
```

All providers and modes use `LLMRequest.api_token` for a request-only
credential override. Never put tokens into YAML, reports or source control.
