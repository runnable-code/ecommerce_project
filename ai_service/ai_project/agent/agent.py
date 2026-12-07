from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

from ai_project.agent.harness.middleware.scope import SkillScopeMiddleware
from ai_project.agent.harness.run.context import AgentRuntimeState, AgentRuntimeContext
from ai_project.agent.harness.tools.catalog import TOOL_CATALOG
from ai_project.agent.llm.adapter import get_model_client
from ai_project.agent.llm.output import AgentOutput
from ai_project.agent.llm.prompt import build_system_prompt


def build_agent():
    """
    整个fastapi实例 共用一个agent?
    :return:
    """
    return create_agent(  # type: ignore
        model=get_model_client(),
        system_prompt=build_system_prompt(),
        tools=TOOL_CATALOG.get_agent_tools(),
        middleware=[
            SkillScopeMiddleware()
        ],
        # DeepSeek 不支持原生 json_schema response_format，强制走工具调用
        response_format=ToolStrategy(AgentOutput),
        context_schema=AgentRuntimeContext,
        state_schema=AgentRuntimeState,
        name="智能客服专家"
    )
