import json
import operator
import os
import subprocess
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
    api_key=os.getenv("NVIDIA_API_KEY", "local"),
    timeout=90.0,
)
MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)


# ==========================================
# 1. FERRAMENTAS LOCAIS (TOOLS)
# ==========================================
def list_workspace_files() -> str:
    """Lista os arquivos .gd e .tscn existentes no projeto Godot."""
    files = sorted(
        p.name for p in WORKSPACE.iterdir() if p.is_file() and p.suffix in {".gd", ".tscn", ".godot"}
    )
    return json.dumps({"files": files}, ensure_ascii=False)


def read_workspace_file(filename: str) -> str:
    """Lê o conteúdo de um arquivo existente no workspace do Godot."""
    safe_name = Path(filename).name
    target = WORKSPACE / safe_name
    if not target.exists():
        return f"Erro: arquivo '{safe_name}' não encontrado no workspace."
    return target.read_text(encoding="utf-8")


def write_and_check_script(filename: str, code: str) -> str:
    """Salva um script GDScript no workspace e valida a compilação via Godot 4 headless."""
    safe_name = Path(filename).name
    if not safe_name.endswith(".gd"):
        safe_name += ".gd"

    target = WORKSPACE / safe_name
    target.write_text(code.strip() + "\n", encoding="utf-8")

    proc = subprocess.run(
        ["godot", "--headless", "--path", str(WORKSPACE), "--script", f"res://{safe_name}", "--check-only"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    raw_out = (proc.stdout + "\n" + proc.stderr).strip()
    lines = [line for line in raw_out.splitlines() if not line.startswith("Godot Engine v")]
    compiler_output = "\n".join(lines).strip()

    ok = proc.returncode == 0 and "SCRIPT ERROR" not in compiler_output and "Parse Error" not in compiler_output
    if ok:
        return f"SUCESSO: '{safe_name}' compilado sem erros no Godot 4."
    return f"ERRO DE COMPILAÇÃO em '{safe_name}':\n{compiler_output}"


TOOL_REGISTRY = {
    "list_workspace_files": list_workspace_files,
    "read_workspace_file": read_workspace_file,
    "write_and_check_script": write_and_check_script,
}

# Esquema JSON (OpenAI Tool Calling spec) enviado à LLM
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_workspace_files",
            "description": "Lista todos os arquivos (.gd, .tscn, .godot) presentes atualmente no workspace do Godot.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_workspace_file",
            "description": "Lê o código-fonte de um arquivo existente no workspace para inspecionar sinais, métodos e propriedades.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Nome do arquivo, ex: health_component.gd"},
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_and_check_script",
            "description": "Grava um script GDScript completo no workspace e executa o compilador Godot 4 headless (--check-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Nome do arquivo .gd a salvar"},
                    "code": {"type": "string", "description": "Código-fonte GDScript 4 completo"},
                },
                "required": ["filename", "code"],
            },
        },
    },
]


# ==========================================
# 2. ESTADO E NÓS DO GRAFO REACT
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]
    steps: int


def agent_node(state: AgentState) -> dict:
    step = state.get("steps", 0) + 1
    print(f"\n[AGENT - Passo {step}] Raciocinando e escolhendo próxima ação...")

    extra = {"chat_template_kwargs": {"enable_thinking": False}} if "nemotron" in MODEL.lower() else None

    resp = client.chat.completions.create(
        model=MODEL,
        messages=state["messages"],
        tools=TOOLS_SCHEMA,
        tool_choice="auto",
        temperature=0.1,
        max_tokens=4096,
        extra_body=extra,
    )

    msg = resp.choices[0].message
    assistant_msg: dict = {"role": "assistant", "content": msg.content or ""}

    if msg.tool_calls:
        assistant_msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
        nomes = [tc.function.name for tc in msg.tool_calls]
        print(f"   -> Modelo solicitou ferramentas: {nomes}")
    else:
        print("   -> Modelo finalizou a tarefa.")

    return {"messages": [assistant_msg], "steps": step}


def tool_executor_node(state: AgentState) -> dict:
    last_msg = state["messages"][-1]
    tool_messages = []

    for tc in last_msg.get("tool_calls", []):
        fn_name = tc["function"]["name"]
        raw_args = tc["function"]["arguments"]

        try:
            args = json.loads(raw_args) if raw_args else {}
            print(f"   [TOOL:{fn_name}] Executando com args={list(args.keys())}...")
            fn = TOOL_REGISTRY.get(fn_name)
            result = fn(**args) if fn else f"Erro: ferramenta '{fn_name}' desconhecida."
        except Exception as e:
            result = f"Erro ao executar '{fn_name}': {e}"

        preview = result.splitlines()[0] if result else ""
        print(f"      <- Retorno: {preview[:100]}")

        tool_messages.append(
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": result,
            }
        )

    return {"messages": tool_messages}


def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    last_msg = state["messages"][-1]
    if state.get("steps", 0) >= 8:
        print("   [GUARDRAIL] Limite máximo de 8 passos atingido.")
        return END
    if last_msg.get("tool_calls"):
        return "tools"
    return END


# ==========================================
# 3. COMPILAÇÃO DO GRAFO
# ==========================================
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_executor_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")

tool_agent = builder.compile()


if __name__ == "__main__":
    initial_messages = [
        {
            "role": "system",
            "content": (
                "Você é um engenheiro autônomo especialista em Godot 4.7+ com acesso a ferramentas do projeto. "
                "Antes de escrever um novo script que integre com o projeto, inspecione os arquivos existentes "
                "usando `list_workspace_files` e `read_workspace_file` para descobrir os nomes reais de métodos e sinais. "
                "Sempre valide seu código com `write_and_check_script` e corrija qualquer erro até compilar sem falhas. "
                "Nunca use tipos customizados externos em anotações de tipo (use `Node`, `Area2D` + `has_method()`)."
            ),
        },
        {
            "role": "user",
            "content": (
                "Inspecione os componentes já existentes no workspace e crie um script `player_2d.gd` "
                "(estendendo `CharacterBody2D`) que integre com os nós filhos de vida/hurtbox do workspace, "
                "conectando-se aos sinais reais encontrados nos arquivos."
            ),
        },
    ]

    final_state = tool_agent.invoke({"messages": initial_messages, "steps": 0})
    print("\n================ RESPOSTA FINAL DO AGENTE ================")
    print(final_state["messages"][-1]["content"])
