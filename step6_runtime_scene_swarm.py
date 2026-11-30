import hashlib
import json
import operator
import subprocess
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from step5_agentic_rag import DOC_INDEX, MODEL, WORKSPACE, client

_LAST_TEST_HASH: str = ""


# ==========================================
# 1. PREPARAÇÃO DO WORKSPACE E FERRAMENTAS
# ==========================================
def prepare_workspace() -> None:
    """Remove artefatos de testes anteriores e inicializa o cache .godot headless."""
    for stale in ("test_runtime_scene.gd", "runtime_validation_scene.tscn"):
        path = WORKSPACE / stale
        if path.exists():
            path.unlink()

    subprocess.run(
        ["godot", "--headless", "--audio-driver", "Dummy", "--path", str(WORKSPACE), "--import"],
        capture_output=True,
        text=True,
        timeout=20,
    )


def search_godot_docs(query: str, top_k: int = 2) -> str:
    results = DOC_INDEX.search(query=query, top_k=top_k)
    return "\n\n".join(
        f"--- Fonte: {r['source']} (RRF={r['rrf_score']}) ---\n{r['content']}"
        for r in results
    )


def list_workspace_files() -> str:
    files = sorted(
        p.name for p in WORKSPACE.iterdir() if p.is_file() and p.suffix in {".gd", ".tscn", ".godot"}
    )
    return json.dumps({"files": files}, ensure_ascii=False)


def read_workspace_file(filename: str) -> str:
    safe_name = Path(filename).name
    target = WORKSPACE / safe_name
    if not target.exists():
        return f"Erro: arquivo '{safe_name}' não encontrado."
    return target.read_text(encoding="utf-8")


def _clean_godot_output(stdout: str | bytes | None, stderr: str | bytes | None) -> str:
    out_str = stdout.decode("utf-8", errors="replace") if isinstance(stdout, bytes) else (stdout or "")
    err_str = stderr.decode("utf-8", errors="replace") if isinstance(stderr, bytes) else (stderr or "")
    raw = (out_str + "\n" + err_str).strip()
    ignored_prefixes = ("Godot Engine v", "====")
    lines = [line for line in raw.splitlines() if line.strip() and not line.startswith(ignored_prefixes)]
    return "\n".join(lines).strip()


def run_runtime_scene_test(scene_tscn: str, test_code: str) -> str:
    """Grava `runtime_validation_scene.tscn` e `test_runtime_scene.gd` e executa a cena real no Godot 4 headless."""
    global _LAST_TEST_HASH
    payload_hash = hashlib.sha256((scene_tscn.strip() + "\n---\n" + test_code.strip()).encode("utf-8")).hexdigest()
    if payload_hash == _LAST_TEST_HASH:
        return "DUPLICATE_PAYLOAD: Você enviou exatamente o mesmo código/cena da tentativa anterior."
    _LAST_TEST_HASH = payload_hash

    scene_path = WORKSPACE / "runtime_validation_scene.tscn"
    script_path = WORKSPACE / "test_runtime_scene.gd"

    scene_path.write_text(scene_tscn.strip() + "\n", encoding="utf-8")
    script_path.write_text(test_code.strip() + "\n", encoding="utf-8")

    try:
        proc = subprocess.run(
            [
                "godot",
                "--headless",
                "--audio-driver",
                "Dummy",
                "--path",
                str(WORKSPACE),
                "res://runtime_validation_scene.tscn",
            ],
            capture_output=True,
            text=True,
            timeout=12,
        )
        runtime_output = _clean_godot_output(proc.stdout, proc.stderr)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        runtime_output = _clean_godot_output(exc.stdout, exc.stderr)
        exit_code = -1

    has_script_errors = any(
        err in runtime_output for err in ("SCRIPT ERROR", "Parse Error", "Assertion failed", "TEST_FAILED")
    )
    if "RUNTIME_TEST_PASSED" in runtime_output and not has_script_errors:
        clean_lines = [ln for ln in runtime_output.splitlines() if not ln.startswith("handle_crash")]
        return f"SUCESSO EM RUNTIME ('runtime_validation_scene.tscn'):\n" + "\n".join(clean_lines[:10])

    if exit_code == -1:
        return (
            "TIMEOUT DE RUNTIME (12s). Logs capturados antes do travamento:\n"
            f"{runtime_output or '(nenhum log — certifique-se de chamar get_tree().quit(0) ao final do teste)'}"
        )
    return f"FALHA EM RUNTIME (exit={exit_code}):\n{runtime_output}"


TOOL_REGISTRY = {
    "search_godot_docs": search_godot_docs,
    "list_workspace_files": list_workspace_files,
    "read_workspace_file": read_workspace_file,
    "run_runtime_scene_test": run_runtime_scene_test,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_godot_docs",
            "description": "Consulta a documentação técnica do Godot 4.7+ via busca híbrida (embeddings + BM25).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_workspace_files",
            "description": "Lista arquivos (.gd, .tscn, .godot) no workspace.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_workspace_file",
            "description": "Lê o conteúdo de um arquivo no workspace.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_runtime_scene_test",
            "description": (
                "Salva `runtime_validation_scene.tscn` e `test_runtime_scene.gd` (`extends Node2D`) "
                "e executa a cena real diretamente no Godot 4 headless."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scene_tscn": {"type": "string", "description": "Conteúdo completo do arquivo .tscn (format=3)"},
                    "test_code": {"type": "string", "description": "Código GDScript do nó raiz Arena (extends Node2D)"},
                },
                "required": ["scene_tscn", "test_code"],
            },
        },
    },
]


# ==========================================
# 2. GRAFO COM CHECKPOINTER (MEMORYSAVER)
# ==========================================
class RuntimeAgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]
    steps: int
    duplicate_hits: int


def agent_node(state: RuntimeAgentState) -> dict:
    step = state.get("steps", 0) + 1
    print(f"\n[AGENT - Passo {step}] Planejando e verificando...")

    extra = {"chat_template_kwargs": {"enable_thinking": False}} if "nemotron" in MODEL.lower() else None
    resp = client.chat.completions.create(
        model=MODEL,
        messages=state["messages"],
        tools=TOOLS_SCHEMA,
        tool_choice="auto",
        temperature=0.15,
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
        print(f"   -> Ferramentas: {[tc.function.name for tc in msg.tool_calls]}")
    else:
        print("   -> Validação em runtime concluída.")

    return {"messages": [assistant_msg], "steps": step}


def tool_executor_node(state: RuntimeAgentState) -> dict:
    last_msg = state["messages"][-1]
    tool_messages = []
    dup_hits = state.get("duplicate_hits", 0)

    for tc in last_msg.get("tool_calls", []):
        fn_name = tc["function"]["name"]
        raw_args = tc["function"]["arguments"]
        try:
            args = json.loads(raw_args) if raw_args else {}
            shown = {
                k: (v if k not in {"scene_tscn", "test_code"} else f"<{len(v)} chars>")
                for k, v in args.items()
            }
            print(f"   [TOOL:{fn_name}] args={shown}")
            fn = TOOL_REGISTRY.get(fn_name)
            result = fn(**args) if fn else f"Erro: ferramenta '{fn_name}' desconhecida."
        except Exception as e:
            result = f"Erro ao executar '{fn_name}': {e}"

        if result.startswith("DUPLICATE_PAYLOAD"):
            dup_hits += 1

        lines = [ln.strip() for ln in result.splitlines() if ln.strip()]
        preview = " | ".join(lines[:6])
        print(f"      <- {preview[:260]}")
        tool_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

    return {"messages": tool_messages, "duplicate_hits": dup_hits}


def should_continue(state: RuntimeAgentState) -> Literal["tools", "__end__"]:
    if state.get("duplicate_hits", 0) >= 2:
        print("   [GUARDRAIL] Loop repetitivo detectado — encerrando execução.")
        return END
    if state.get("steps", 0) >= 10:
        print("   [GUARDRAIL] Limite máximo de 10 passos atingido.")
        return END
    if state["messages"][-1].get("tool_calls"):
        return "tools"
    return END


builder = StateGraph(RuntimeAgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_executor_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")

memory = MemorySaver()
runtime_agent = builder.compile(checkpointer=memory)


if __name__ == "__main__":
    prepare_workspace()
    DOC_INDEX.build()

    config = {"configurable": {"thread_id": "godot-runtime-validation-01"}}
    initial_messages = [
        {
            "role": "system",
            "content": (
                "Você é um engenheiro de QA e Gameplay em Godot 4.7+ responsável por validar sistemas em tempo de execução.\n"
                "Regras obrigatórias:\n"
                "1. Leia `health_component.gd` e `platformer_controller_2d.gd` para conferir os nomes exatos de métodos e sinais.\n"
                "2. NUNCA use nomes de classes customizadas (`PlatformerController2D`, `HealthComponent`) em anotações de tipo no `test_code`; use apenas `Node` ou `CharacterBody2D`.\n"
                "3. Monte `scene_tscn` no formato Godot 4 (`[gd_scene load_steps=4 format=3]`) com 3 `ext_resource`:\n"
                "   - `id=\"1_test\"` -> `res://test_runtime_scene.gd`\n"
                "   - `id=\"2_player\"` -> `res://platformer_controller_2d.gd`\n"
                "   - `id=\"3_health\"` -> `res://health_component.gd`\n"
                "   E 3 nós na hierarquia:\n"
                "   - `[node name=\"Arena\" type=\"Node2D\"]` com `script = ExtResource(\"1_test\")`\n"
                "   - `[node name=\"Player\" type=\"CharacterBody2D\" parent=\".\"]` com `script = ExtResource(\"2_player\")`\n"
                "   - `[node name=\"HealthComponent\" type=\"Node\" parent=\"Player\"]` com `script = ExtResource(\"3_health\")`\n"
                "4. No `test_code` (`extends Node2D`), implemente `func _ready() -> void:` fazendo:\n"
                "   - Registrar ações ausentes: `for act in [\"jump\", \"dash\"]: if not InputMap.has_action(act): InputMap.add_action(act)`\n"
                "   - Aguardar 1 frame (`await get_tree().process_frame`) para garantir que `_ready()` dos filhos executou.\n"
                "   - Obter `var player: Node = get_node(\"Player\")` e `var health: Node = player.get_node(\"HealthComponent\")`.\n"
                "   - Conectar sinais usando um Dictionary mutável (`var stats := {\"damaged_count\": 0, \"last_hp\": -1, \"died\": false}`).\n"
                "   - Chamar `player.call(\"take_damage\", 30)` e verificar `int(player.call(\"get_health\")) == 70` e `stats[\"damaged_count\"] == 1`.\n"
                "   - Chamar `player.call(\"take_damage\", 70)` e verificar `int(player.call(\"get_health\")) == 0` e `stats[\"died\"] == true`.\n"
                "   - Imprimir `RUNTIME_TEST_PASSED` e chamar `get_tree().quit(0)` se tudo passar (ou imprimir `TEST_FAILED: <motivo>` e chamar `get_tree().quit(1)` se falhar)."
            ),
        },
        {
            "role": "user",
            "content": (
                "Valide em runtime (cena real no Godot 4 headless) a integração entre `platformer_controller_2d.gd` e "
                "`health_component.gd` usando `run_runtime_scene_test`."
            ),
        },
    ]

    final_state = runtime_agent.invoke(
        {"messages": initial_messages, "steps": 0, "duplicate_hits": 0},
        config=config,
    )

    saved_snapshot = runtime_agent.get_state(config)
    print("\n================ CHECKPOINT DO LANGGRAPH ================")
    print(f"Thread ID: {config['configurable']['thread_id']}")
    print(f"Checkpoint ID: {saved_snapshot.config['configurable']['checkpoint_id']}")
    print(f"Total de mensagens no estado persistido: {len(saved_snapshot.values['messages'])}")

    print("\n================ RESPOSTA FINAL ================\n")
    print(final_state["messages"][-1]["content"])
