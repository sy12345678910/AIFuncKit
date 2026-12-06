# AIFuncKit

## What is it and what can it do?

AIFuncKit- Python framework for AI task orchestration. Probably, sometimes you need, that AI can call some functions, but all what can do this is stuck. It or is slow, or work bad, or even doesn't still work. And AIFuncKit can help you. Out of the box it includes: 
- Decompose a prompt into tasks;
- Select function from user prompt;
- Extract arguments from this;
- Execute method;
- Write down to RAG memory;
- Validate data;
- Protect against prompt injection.

Also, it supports:

- Different variants of execution;
- Levels of logging;
- State management and emergency_halt;
- pretty simple SDK for developer of it;
- Pydantic, Ollama, NumPy, AIOSQLite, ONNX Runtime, different APIs for AI;
- Custom exceptions.

## Code Examples


### 1. Quickstart
Start work with it pretty simple. Define your functions, wrap them in `@engine.action`, and let the orchestrator figure out what needs to be called. Example is below
    
```python
import asyncio
from aifunckit import AIEngine

engine = AIEngine(
    ai_model="gemma4:e4b", # select AI model
    provider="ollama" # select, where you can download model. Right now, in AIFuncKit is available ollama, anthropic, openai, google gemini (gemini), llama_cpp, hugging face (hf, hugging_face) 
)

# 1. Register simple actions with type hints
@engine.action(description="Get current system resource statistics")
def get_system_stats() -> dict:
    return {"cpu_percent": 14.2, "ram_free_gb": 6.8}

@engine.action(description="Send an alert message to administrator")
def send_alert(message: str) -> str:
    print(f"Notification: {message}")
    return "sent"

async def main():
    await engine.initialize()

    # The model inspects actions, matches parameters, and executes:
    results = await engine.run_engine("Check system health and notify admin if something looks off")
    print(results)

if __name__ == "__main__":
    asyncio.run(main())
```

---

### Human approval for actions

Some actions can be executed without a check, but not every action should. With `is_acceptable_by_default=False` AIFuncKit does not execute an action without approval. You can give `approval_callback` to engine. It can be sync or async and framework waits for the result.

```python
import asyncio
from aifunckit import AIEngine

async def approval_callback(action_name: str, args: dict) -> bool:
    print(f"Approve '{action_name}' with arguments {args}?")
    answer = await asyncio.to_thread(input, "y/n: ")
    return answer.strip().lower() in ("y", "yes")

engine = AIEngine(approval_callback=approval_callback)

@engine.action(
    description="Delete temporary files",
    is_acceptable_by_default=False,
)
def delete_temp_files(directory: str) -> str:
    return f"Temporary files from {directory} are deleted"
```

If action is not approved and callback is not given, it fails closed — action will not execute.

### Track execution progress

Execution progress can be received as domain events. It is useful for UI, terminals and external application state, and does not require parsing log files.

```python
from aifunckit.events import ProgressStatus

unsubscribe = engine.subscribe_to_progress(on_progress)

def on_progress(event):
    print(event.action_name, event.status, event.progress)

    if event.status == ProgressStatus.TIMED_OUT:
        print("Action reached timeout")
```

Available statuses: `STARTED`, `RUNNING`, `COMPLETED`, `FAILED`, `TIMED_OUT`, `REJECTED`. Call `unsubscribe()` when subscriber is not needed.

---

### 2. Building a Plugin (when one function is not enough)
Probably, if you used it, you would have a situation, when you have a lot of functions, and select every of them is not convenient. And here is the decision: you can use plugins. Plugins is a class, which is inherited from BasePlugin class. Here you must set a field `plugin_name`, code your methods and register it into engine. Also, for convenient, you can use `type` field.

```python
import asyncio
from aifunckit import AIEngine, BasePlugin, describe

class BackupPlugin(BasePlugin):
    plugin_name = "backup"

    def __init__(self):
        super().__init__()
        self.last_backup = None

    # method for plugin
    @describe("Create an archive of a specified directory")
    def create_backup(self, directory: str, archive_name: str) -> str:
        self.last_backup = f"/backups/{archive_name}.tar.gz"
        return f"Created {self.last_backup} from {directory}"

    def get_live_context(self) -> dict:
        # Context automatically synced into pipeline environment state
        return {"last_backup": self.last_backup}


async def main():
    engine = AIEngine(provider="ollama")
    engine.register_plugin(BackupPlugin())
    await engine.initialize()

    await engine.run_engine("Make a backup of /var/log into weekly_logs")

if __name__ == "__main__":
    asyncio.run(main())
```

---

### 3. Reliability: Circuit Breaker & Emergency Stop
Sometimes, you want to stop pipeline for some reasons. Here I made a emergency halt. You can stop it by `engine.stop_engine()` and before AI destroys everything what it can. To repear it use `engine.resume_engine()` Also, you can give for it how many times exceptions can be raised using `failure_threshgolder`.

```python
import asyncio
from aifunckit import AIEngine
from exceptions.pipeline_exceptions import CircuitBreakerOpenException

engine = AIEngine(
    provider="ollama",
    failure_threshold=3  # Trip the fuse after 3 consecutive errors
)

# You can also manually pull the emergency brake at any time
def handle_danger_signal():
    engine.stop_engine("Hardware overheating signal received!")

async def main():
    await engine.initialize()

    try:
        # If consecutive actions keep failing, the circuit breaker halts the whole pipeline
        # without crashing the main application.
        await engine.run_engine("Attempt to sync remote drive")
    except CircuitBreakerOpenException as exc:
        print(f"Safety engaged: {exc}")

    # Resume when safe
    engine.resume_engine()
```


### 4. Logging
Every software should have a logging system for catching errors. Here you have couple levels of logging.
-  **"silent", "none", "off", "disabled", "0"**. it's not logging anything. It's not recommended by me in production, but if you need it, you can use
- **"critical", "fatal", "error", "1"**. That's logging only critical errors.
- **"warning", "warn", "2"**. That's logging errors and warnings. I recommend it in production.
- **"all", "debug", "verbose", "info", "3"**. That's logging everything. I recommend it when you test your software.

### 5. Other Arguments And Methods Of AIEngine
Here is other argument for configure engine and methods for working with it

#### AIEngine Arguments (`__init__`)

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `ai_model` | `str` | `"gemma4:e4b"` | Name of the LLM used for decomposition and argument extraction. |
| `context_window` | `int` | `4096` | Context window size in tokens. |
| `db_path` | `Path \| str` | `Path("aifunckit_runtine")` | Path to the SQLite database for RAG memory and cache. |
| `provider` | `str` | `"ollama"` | AI provider (`"ollama"`, `"google_gemini"`, `"anthropic"`, etc.). |
| `emb_model` | `str` | `"paraphrase-multilingual-MiniLM-L12-v2"` | Embedding model name used by FastEmbed/ONNX. |
| `routing_model` | `str` | `"vector"` | Method routing strategy (`"vector"`, `"text"`). |
| `verbose` | `Optional[bool]` | `None` | Enable verbose console logging. |
| `log_to_file` | `Optional[str]` | `"aifunckit.log"` | Log file path (`None` to disable file logging). |
| `log_level` | `Optional[str \| int]` | `None` | Logging level (`"DEBUG"`, `"INFO"`, `"WARNING"`, `"ERROR"`). |
| `failure_threshold` | `int` | `3` | Maximum consecutive errors before Circuit Breaker halts the pipeline. |
| `prompt_injection_protection` | `Optional[List[str]]` | `None` | Additional regex patterns for prompt injection guardrails. |
| `max_prompt_length` | `int` | `4096` | Maximum allowed length of a user prompt. |
| `guard_model_path`  | `str` | `None` | Path to model for sanitizer. |
| `guard_tokenizer_path` | `str` | `None` | Path to tokenizer of sanitizer model. |
| `guard_threshold` | `float` | `0.85` | Threshold for sanitizer model. |
| `approval_callback` | `Callable[[str, dict], Awaitable[bool] \| bool] \| None` | `None` | Optional sync or async callback for action approval. |

#### AIEngine Methods

| Method | Parameters | Returns | Description |
| :--- | :--- | :--- | :--- |
| `initialize()` | *None* | `None` | Async. Preloads embedding models and initializes SQLite RAG storage. |
| `action(description, name=None, is_acceptable_by_default=True)` | `description: str`, `name: Optional[str] = None`, `is_acceptable_by_default: bool = True` | `Decorator` | Decorator to register a standalone function as an executable action. |
| `register_plugin(obj)` | `obj: BasePlugin` | `None` | Registers an instance of a plugin and all its decorated action methods. |
| `delete_plugin(name)` | `name: str` | `None` | Removes a plugin and all its associated actions from the engine. |
| `run_engine(user_prompt)` | `user_prompt: str` | `List[Dict[str, Any]]` | Async. Decomposes prompt, selects topology, and executes matching actions. |
| `get_current_global_context()` | *None* | `dict[str, Any]` | Collects and returns live context dictionaries from all registered plugins. |
| `resume_engine()` | *None* | `None` | Resets the Circuit Breaker and restores the engine to operational state. |
| `delete_engine()` | *None* | `None` | Async. Graceful shutdown: closes DB, stops tasks, and frees memory. |
| `subscribe_to_progress(subscriber)` | `subscriber: Callable` | `Callable[[], None]` | Subscribes to runtime progress domain events and returns an unsubscribe function. |

## 6 Exceptions Reference

All custom exceptions inherit from the base framework exception class `__AIBaseException` (or specific domain base classes) to allow granular error handling.

| Category | Exception | Module | When Raised / Description |
| :--- | :--- | :--- | :--- |
| **Plugins & Routing** | `PluginNotFoundError` | `.exceptions.exceptions` | Raised when vector similarity score is below the confidence threshold or no registered plugin matches the task. |
| | `PluginForDeleteNotFoundError` | `aifunckit.exceptions.exceptions` | Raised when attempting to delete or unregister a plugin that does not exist in the registry. |
| | `RoutingModeDoesNotExist` | `aifunckit.exceptions.exceptions` | Raised when an unknown routing mode string is provided (supported modes: `vector`, `text`). |
| **Security & Guardrails** | `PromptInjectionError` | `aifunckit.exceptions.prompt_exeption` | Raised when suspicious prompt injection patterns or adversarial jailbreaks are detected (via regex or ONNX neural guard). |
| | `TooLongPromptError` | `aifunckit.exceptions.prompt_exeption` | Raised when the user prompt exceeds the configured `max_prompt_length` limit. |
| **Pipeline & Runtime** | `InvalidPipelineStateException` | `aifunckit.exceptions.pipeline_exceptions` | Raised during pre-execution state validation if required context keys, plugins, or metadata are missing. |
| | `CircuitBreakerOpenException` | `aifunckit.exceptions.pipeline_exceptions` | Raised by `BreakCircusService` when consecutive execution failures exceed the safety threshold. |
| | `HumansStopPipelineException` | `aifunckit.exceptions.pipeline_exceptions` | Raised when an operator or human-in-the-loop signal triggers an emergency stop of the running pipeline. |
| **Vector & Embeddings** | `VectorGenerationError` | `aifunckit.exceptions.vector_exceptions` | Raised when text encoding or vector extraction fails in `EmbeddingService`. |
| | `FetchVectorError` | `aifunckit.exceptions.vector_exceptions` | Raised when vector retrieval or cosine distance calculation between vectors fails. |
| **Database & Memory** | `DBConnectionError` | `aifunckit.exceptions.db_exceptions` | Raised when connecting to or initializing the SQLite runtime memory database fails. |
| | `DBArchiveError` | `exceptions.db_exceptions` | Raised when archiving, snapshotting, or persisting memory records encounters a storage fault. |

## 7 Self-Heiling
Sometimes, model can have some kind of mistakes, and after this it can fill up the memory. And It's solution! • If a cached plan fails, it gets dropped after several failures.

## Architecture and algorithm of framework

### Algorithm
```
User Prompt
   │
   ▼
Circuit Breaker ──► Guardrails (Sanitizer)
                          │
                          ▼
               ┌─── RAG Fast-Path ───┐
               │ (similarity >= 0.92)│
          [First level]         [Second level]
               │                     │
               │                     ▼
               │         LLM Prompt Decomposition
               │                     │
               └──────────┬──────────┘
                          ▼
         Composite Recursive Pipeline Execution
    (Sequential / Parallel / Conditional / Loop / ForEach / Timeout)
      ├── 1. Semantic Plugin Routing (FastEmbed + NumPy)
      ├── 2. Typed Argument Extraction (LLM + Pydantic)
      └── 3. Safe Action Execution (with State Snapshot & Rollback)
                          │
                          ▼
             Self-Healing RAG Memory Update
```

#### Description
- User Prompt: the prompt you enter, which will serve as the material for the work.
- [Guardrails (Sanitizer)](aifunckit/_internal/orchestrator/services/sanitizer.py): here system is protected prompt from forbidden patterns or prompt injection and some jailbreaks. It have 2 steps:
    - regex patterns. It's base protection. If you need, you can check it [here](aifunckit/_internal/orchestrator/services/sanitizer.py#L16-L24)
    - LLM sanitizer. Here I use an LLM to protect from other. If you need it, you should include it in parameters in the AIEngine `guard_threshold`, `guard_tokenizer_path`, `guard_model_path`. More about arguments is [here](README.md#L172-L175).
- [RAG Memory Lookup](aifunckit/_internal/memory/rag.py): it's memory of model. Here is downloaded all data from decomposition and will use model for work. It can help model work with your prompt and task. Data from here is using on [prompt decomposition](README.md#L206) and [extracting arguments](README.md#L210).
- [RAG Fast-Path](aifunckit/_internal/orchestrator/orchestrator_services/fast_path_step.py): it's the fastest way to select function and first level of architecture. It uses semantic calling to select method. 
- [Decomposition](aifunckit/_internal/orchestrator/services/): it's second level of architecure. Here prompt is being processed this stage divide into several substages:
    - [prompt decomposition](aifunckit/_internal/orchestrator/services/prompt_decomposition.py). Here prompt is divided by tasks.
    - [plugin routing](aifunckit/_internal/orchestrator/services/plugin_routing.py). Here system is selected method or function for executing. It select callable object and push to the next substage. It can do it by 2 methods:
        - Vector routing (by default). It use NumPy matrix for select and encoded by fastembed.
        - BLM routing. It use BLM model for select. 
    - [extracting arguments](aifunckit/_internal/orchestrator/services/argument_extraction.py). This substage is extracting arguments using LLM. It also use memory for more correct work. Also, It need types for correct work. And for this reason you must use type hints.
- [Topology resolver](aifunckit/_internal/orchestrator/topology_resolver.py). It's select, how it will execute. This can be done in the following way:
    - [Sequential](aifunckit/_internal/orchestrator/pipelines/sequential.py)
    - [Parallel](aifunckit/_internal/orchestrator/pipelines/parallel.py)
    - [Conditional](aifunckit/_internal/orchestrator/pipelines/conditional.py)
    - [Loop](aifunckit/_internal/orchestrator/pipelines/loop.py)
    - [For each loop](aifunckit/_internal/orchestrator/pipelines/for_each_loop.py)
    - [Timeout](aifunckit/_internal/orchestrator/pipelines/timeout.py)
- [Pipeline Execution](aifunckit/_internal/orchestrator/pipelines/import_strategies/): Here pipeline is executed methods. It have the same variants of executing as topology resolver.


### Architecture of project
```
AIFuncKit/
├── pyproject.toml                  # Package configuration, dependencies, and Hatchling build settings
├── pytest.ini                      # Pytest async configuration
├── README.md
│── aifunckit/                  # Public PyPI package
│   ├── __init__.py             # Public exports: AIEngine, BasePlugin, describe, exceptions
│   ├── engine.py               # AIEngine facade (entry point for users)
│   ├── sdk.py                  # Plugin SDK: BasePlugin and @describe decorator
│   ├── exceptions/             # Public exception hierarchy (pipeline, prompt, vector, DB)
│   └── _internal/              # Private runtime implementation (not part of public API)
│       ├── log_config.py       # Queued async-safe logging setup
│       ├── engine/             # Engine internals: PluginRegisterClass & RuntimeManager
│       ├── orchestrator/       # MasterOrchestrationEngine, TopologyResolver, services & pipelines
│       │   ├── pipelines/      # BasePipeline facade, StepExecuter, NodeSolver, ValidationManager & topologies
│       │   └── services/       # Decomposition, routing, argument extraction, sanitizer, circuit breaker
│       ├── memory/             # SQLite + vector RAG memory & embeddings
│       ├── model_provide/      # LLM provider adapters (Ollama, Gemini, Anthropic, OpenAI, HF, llama.cpp)
│       └── schemas/            # Pydantic data & context models
└── tests/                          # Unit & integration test suite
```

## License
This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.