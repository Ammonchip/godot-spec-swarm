import hashlib
import json
import operator
import subprocess
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from step5_agentic_rag import DOC_INDEX, DOCS_DIR, MODEL, WORKSPACE, client

_LAST_DEMO_HASH: str = ""

INPUT_DOC = """# InputMap e Construção Procedural de Nós (Godot 4.7+)

## Registrar Ações e Teclas no InputMap
O singleton global `InputMap` utiliza `add_action()` e `action_add_event()` (nunca `add_event` nem `add_event_to_action`), instanciando um `InputEventKey.new()` separado para cada tecla:

    if not InputMap.has_action("jump"):
        InputMap.add_action("jump")
        var ev_space := InputEventKey.new()
        ev_space.physical_keycode = KEY_SPACE
        InputMap.action_add_event("jump", ev_space)

## Criar Plataformas e Colisores via Código
Para gerar corpos físicos visíveis sem assets externos:

    var body := StaticBody2D.new()
    body.position = Vector2(400, 500)
    var col := CollisionShape2D.new()
    var shape := RectangleShape2D.new()
    shape.size = Vector2(800, 40)
    col.shape = shape
    body.add_child(col)

    var rect := ColorRect.new()
    rect.size = shape.size
    rect.position = -shape.size * 0.5
    rect.color = Color(0.3, 0.35, 0.4)
    body.add_child(rect)
    add_child(body)
"""


def ensure_demo_docs() -> None:
    doc_path = DOCS_DIR / "input_and_procedural_nodes.md"
    if not doc_path.exists():
        doc_path.write_text(INPUT_DOC.strip() + "\n", encoding="utf-8")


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


def build_and_smoke_test_demo(demo_script_code: str) -> str:
    """Valida sintaxe (--check-only), grava `demo_playable.tscn` e roda smoke test headless."""
    global _LAST_DEMO_HASH
    code_hash = hashlib.sha256(demo_script_code.strip().encode("utf-8")).hexdigest()
    if code_hash == _LAST_DEMO_HASH:
        return "DUPLICATE_PAYLOAD: Você enviou exatamente o mesmo código da tentativa anterior. Corrija o erro antes de reenviar."
    _LAST_DEMO_HASH = code_hash

    script_path = WORKSPACE / "demo_arena.gd"
    scene_path = WORKSPACE / "demo_playable.tscn"

    script_path.write_text(demo_script_code.strip() + "\n", encoding="utf-8")

    # 1. Pre-flight check rápido de sintaxe (evita esperar timeout em Parse Error)
    check_proc = subprocess.run(
        ["godot", "--headless", "--path", str(WORKSPACE), "--script", "res://demo_arena.gd", "--check-only"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    check_out = _clean_godot_output(check_proc.stdout, check_proc.stderr)
    if check_proc.returncode != 0 or "SCRIPT ERROR" in check_out or "Parse Error" in check_out:
        return f"ERRO DE COMPILAÇÃO em 'demo_arena.gd':\n{check_out}"

    # 2. Gera a cena e executa o smoke test em runtime
    scene_path.write_text(
        '[gd_scene load_steps=2 format=3]\n\n'
        '[ext_resource type="Script" path="res://demo_arena.gd" id="1_demo"]\n\n'
        '[node name="DemoArena" type="Node2D"]\n'
        'script = ExtResource("1_demo")\n',
        encoding="utf-8",
    )

    try:
        proc = subprocess.run(
            [
                "godot",
                "--headless",
                "--audio-driver",
                "Dummy",
                "--path",
                str(WORKSPACE),
                "res://demo_playable.tscn",
                "--",
                "--smoke-test",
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

    has_errors = any(
        err in runtime_output for err in ("SCRIPT ERROR", "Parse Error", "Assertion failed", "DEMO_FAILED")
    )
    if "RUNTIME_DEMO_OK" in runtime_output and not has_errors:
        clean_lines = [ln for ln in runtime_output.splitlines() if not ln.startswith("handle_crash")]
        return "SUCESSO: 'demo_playable.tscn' validada em smoke test:\n" + "\n".join(clean_lines[:10])

    if exit_code == -1:
        return (
            "TIMEOUT (12s): verifique se `--smoke-test` em `OS.get_cmdline_user_args()` chama `get_tree().quit(0)`.\n"
            f"Logs: {runtime_output}"
        )
    return f"FALHA NO SMOKE TEST (exit={exit_code}):\n{runtime_output}"


TOOL_REGISTRY = {
    "search_godot_docs": search_godot_docs,
    "list_workspace_files": list_workspace_files,
    "read_workspace_file": read_workspace_file,
    "build_and_smoke_test_demo": build_and_smoke_test_demo,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_godot_docs",
            "description": "Consulta a documentação do Godot 4.7+ via busca híbrida (embeddings + BM25).",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_workspace_files",
            "description": "Lista os scripts existentes no workspace do Godot.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_workspace_file",
            "description": "Lê o código de um script no workspace.",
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
            "name": "build_and_smoke_test_demo",
            "description": (
                "Salva `demo_arena.gd` (`extends Node2D`), gera `demo_playable.tscn` e executa "
                "um smoke test headless passando `--smoke-test`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "demo_script_code": {"type": "string", "description": "Código GDScript 4 completo de demo_arena.gd"},
                },
                "required": ["demo_script_code"],
            },
        },
    },
]


class DemoAgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]
    steps: int
    duplicate_hits: int


def agent_node(state: DemoAgentState) -> dict:
    step = state.get("steps", 0) + 1
    print(f"\n[AGENT - Passo {step}] Montando fase jogável...")

    extra = {"chat_template_kwargs": {"enable_thinking": False}} if "nemotron" in MODEL.lower() else None
    resp = client.chat.completions.create(
        model=MODEL,
        messages=state["messages"],
        tools=TOOLS_SCHEMA,
        tool_choice="auto",
        temperature=0.15,
        max_tokens=6144,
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
        print("   -> Fase jogável concluída.")

    return {"messages": [assistant_msg], "steps": step}


def tool_executor_node(state: DemoAgentState) -> dict:
    last_msg = state["messages"][-1]
    tool_messages = []
    dup_hits = state.get("duplicate_hits", 0)

    for tc in last_msg.get("tool_calls", []):
        fn_name = tc["function"]["name"]
        raw_args = tc["function"]["arguments"]
        try:
            args = json.loads(raw_args) if raw_args else {}
            shown = {k: (v if k != "demo_script_code" else f"<{len(v)} chars>") for k, v in args.items()}
            print(f"   [TOOL:{fn_name}] args={shown}")
            fn = TOOL_REGISTRY.get(fn_name)
            result = fn(**args) if fn else f"Erro: ferramenta '{fn_name}' desconhecida."
        except Exception as e:
            result = f"Erro ao executar '{fn_name}': {e}"

        if result.startswith("DUPLICATE_PAYLOAD"):
            dup_hits += 1

        lines = [ln.strip() for ln in result.splitlines() if ln.strip()]
        preview = " | ".join(lines[:5])
        print(f"      <- {preview[:240]}")
        tool_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

    return {"messages": tool_messages, "duplicate_hits": dup_hits}


def should_continue(state: DemoAgentState) -> Literal["tools", "__end__"]:
    if state.get("duplicate_hits", 0) >= 2 or state.get("steps", 0) >= 10:
        print("   [GUARDRAIL] Encerrando loop.")
        return END
    if state["messages"][-1].get("tool_calls"):
        return "tools"
    return END


builder = StateGraph(DemoAgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_executor_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")

demo_agent = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    ensure_demo_docs()
    DOC_INDEX.build()

    config = {"configurable": {"thread_id": "godot-playable-demo-01"}}
    initial_messages = [
        {
            "role": "system",
            "content": (
                "Você é um Level Designer e Engenheiro Godot 4.7+. Crie `demo_arena.gd` (`extends Node2D`) que monta uma fase 2D jogável completa via código em `_ready()`.\n"
                "Regras obrigatórias:\n"
                "1. Leia `platformer_controller_2d.gd` e `health_component.gd` antes de programar.\n"
                "2. NUNCA use nomes de classes customizadas em anotações de tipo; carregue scripts com `load(\"res://arquivo.gd\").new()` e tipifique variáveis como `Node`, `CharacterBody2D` ou `Area2D`.\n"
                "3. Em `_enter_tree()`, registre ações no `InputMap` usando `InputMap.add_action(nome)` e `InputMap.action_add_event(nome, ev)` (NUNCA `add_event`), criando um `InputEventKey.new()` separado por tecla (`physical_keycode`): `jump` (`KEY_SPACE` e `KEY_W`) e `dash` (`KEY_SHIFT` e `KEY_K`).\n"
                "4. Monte a cena em `_ready()`:\n"
                "   - **Chão e 3 plataformas**: `StaticBody2D` com `CollisionShape2D` (`RectangleShape2D`) e `ColorRect` cinza/verde para ficarem visíveis.\n"
                "   - **Player**: `load(\"res://platformer_controller_2d.gd\").new()` na posição `Vector2(200, 300)`, com filhos `CollisionShape2D` (32x48), `ColorRect` azul (`Color(0.2, 0.6, 1.0)`), `Camera2D` e `HealthComponent` (`load(\"res://health_component.gd\").new()`, `name = \"HealthComponent\"`).\n"
                "   - **Obstáculo de Dano**: um `Area2D` vermelho (`ColorRect`) sobre o chão na posição `Vector2(520, 440)` com `CollisionShape2D` que chama `body.call(\"take_damage\", 20)` no sinal `body_entered`.\n"
                "   - **HUD (`CanvasLayer` + `Label`)**: mostra `HP: 100` no canto superior esquerdo e atualiza quando `player` emitir `health_changed` (ou `HP: 0 - GAME OVER` se emitir `died`).\n"
                "5. **Modo Smoke Test**: no final de `_ready()`, verifique `var user_args: PackedStringArray = OS.get_cmdline_user_args()`. Se `\"--smoke-test\" in user_args`, aguarde 2 frames (`await get_tree().physics_frame`), valide que o player existe com HP igual a 100, imprima `RUNTIME_DEMO_OK` e chame `get_tree().quit(0)`. Caso contrário (execução normal), NÃO chame `quit()`, deixando o jogo aberto para o usuário jogar!"
            ),
        },
        {
            "role": "user",
            "content": "Gere a demo jogável `demo_playable.tscn` usando `build_and_smoke_test_demo`.",
        },
    ]

    final_state = demo_agent.invoke(
        {"messages": initial_messages, "steps": 0, "duplicate_hits": 0},
        config=config,
    )
    print("\n================ RESUMO DA DEMO ================\n")
    print(final_state["messages"][-1]["content"])
