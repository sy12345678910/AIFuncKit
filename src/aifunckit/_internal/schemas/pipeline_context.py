from pydantic import BaseModel, ConfigDict
from typing import Any, Dict, List, Optional
from aifunckit._internal.schemas.orchestrator_schemas import LLMConfig, MetadataForLLM, ParamsForExecution, PromptConfig
from aifunckit._internal.schemas.domain_schemas import ActionMetadata

class PipelineContext(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    user_prompt: str
    prompt: Optional[PromptConfig] = None
    llm_config: LLMConfig
    metadata: MetadataForLLM
    memory: Any
    embedding: Any

    environment_state: Dict[str, Any] = {}
    decomposed_tasks: List[Any] = []
    execution_results: List[ActionMetadata] = []
    params_for_execution: ParamsForExecution
    prompt_embedding: Optional[Any] = None
    should_abort: bool = False
    skip_decomposition: bool = False
    used_rag_record_id: Optional[int] = None
    capabilities_hash: str = ""