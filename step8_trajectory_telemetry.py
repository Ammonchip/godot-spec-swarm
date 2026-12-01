import hashlib
import json
import operator
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from step5_agentic_rag import DOC_INDEX, MODEL, WORKSPACE, client

TRACES_DIR = Path(__file__).parent / "evals" / "traces"
TRACES_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. FERRAMENTAS DO AGENTE
# ==========================================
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


def write_and_check_script(filename: str, code: str) -> str:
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
    "search_godot_docs": search_godot_docs,
    "list_workspace_files": list_workspace_files,
    "read_workspace_file": read_workspace_file,
    "write_and_check_script": write_and_check_script,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_godot_docs",
            "description": "Consulta a documentação técnica do Godot 4.7+ via busca híbrida (embeddings + BM25).",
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
            "description": "Lista os arquivos existentes no workspace do Godot.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_workspace_file",
            "description": "Lê o código-fonte de um arquivo existente no workspace.",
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
            "name": "write_and_check_script",
            "description": "Salva um script GDScript no workspace e valida a compilação via Godot 4 headless.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "code": {"type": "string"},
                },
                "required": ["filename", "code"],
            },
        },
    },
]


# ==========================================
# 2. ESTADO COM SPANS DE TELEMETRIA
# ==========================================
class TelemetryAgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]
    spans: Annotated[list[dict], operator.add]
    steps: int
    thread_id: str
    report: dict


def agent_node(state: TelemetryAgentState) -> dict:
    step = state.get("steps", 0) + 1
    print(f"\n[AGENT - Turno {step}] Executando inferência ({MODEL})...")

    extra = {"chat_template_kwargs": {"enable_thinking": False}} if "nemotron" in MODEL.lower() else None
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=state["messages"],
        tools=TOOLS_SCHEMA,
        tool_choice="auto",
        temperature=0.1,
        max_tokens=4096,
        extra_body=extra,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    usage = getattr(resp, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0)

    msg = resp.choices[0].message
    assistant_msg: dict = {"role": "assistant", "content": msg.content or ""}
    requested_tools: list[str] = []

    if msg.tool_calls:
        assistant_msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
        requested_tools = [tc.function.name for tc in msg.tool_calls]

    span = {
        "span_type": "llm_call",
        "step": step,
        "model": MODEL,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "requested_tools": requested_tools,
    }

    print(
        f"   -> Latência LLM: {latency_ms}ms | Tokens: {total_tokens} "
        f"(in={prompt_tokens}, out={completion_tokens}) | Tools: {requested_tools or ['FINAL']}"
    )
    return {"messages": [assistant_msg], "spans": [span], "steps": step}


def tool_executor_node(state: TelemetryAgentState) -> dict:
    step = state.get("steps", 0)
    last_msg = state["messages"][-1]
    tool_messages = []
    tool_spans = []

    for tc in last_msg.get("tool_calls", []):
        fn_name = tc["function"]["name"]
        raw_args = tc["function"]["arguments"]

        prior_rag_calls = sum(
            1 for s in state.get("spans", [])
            if s["span_type"] == "tool_call" and s["tool_name"] == "search_godot_docs"
        )

        for tc in last_msg.get("tool_calls", []):
            fn_name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"]

            t0 = time.perf_counter()
            try:
                args = json.loads(raw_args) if raw_args else {}
                if fn_name == "search_godot_docs" and prior_rag_calls >= 3:
                    result = (
                        "LIMITE DE BUSCA ATINGIDO: Você já fez 3 consultas na documentação. "
                        "Use os trechos já recuperados e chame `write_and_check_script` agora."
                    )
                else:
                    if fn_name == "search_godot_docs":
                        prior_rag_calls += 1
                    fn = TOOL_REGISTRY.get(fn_name)
                    result = fn(**args) if fn else f"Erro: ferramenta '{fn_name}' desconhecida."
            except Exception as e:
                args = {}
                result = f"Erro ao executar '{fn_name}': {e}"
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        t0 = time.perf_counter()
        try:
            args = json.loads(raw_args) if raw_args else {}
            fn = TOOL_REGISTRY.get(fn_name)
            result = fn(**args) if fn else f"Erro: ferramenta '{fn_name}' desconhecida."
        except Exception as e:
            args = {}
            result = f"Erro ao executar '{fn_name}': {e}"
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        status = "error" if result.startswith(("Erro", "ERRO")) else "ok"
        args_summary = {
            k: (v if k != "code" else f"<{len(v)} chars>")
            for k, v in args.items()
        }
        sig_raw = json.dumps({"tool": fn_name, "args": args}, sort_keys=True, ensure_ascii=False)
        call_signature = hashlib.sha256(sig_raw.encode("utf-8")).hexdigest()[:12]

        first_line = next((ln.strip() for ln in result.splitlines() if ln.strip()), "")
        print(f"   [TOOL:{fn_name}] status={status} | {latency_ms}ms | {first_line[:110]}")

        tool_spans.append(
            {
                "span_type": "tool_call",
                "step": step,
                "tool_name": fn_name,
                "args_summary": args_summary,
                "call_signature": call_signature,
                "latency_ms": latency_ms,
                "status": status,
                "output_preview": first_line[:160],
            }
        )
        tool_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

    return {"messages": tool_messages, "spans": tool_spans}


def reporter_node(state: TelemetryAgentState) -> dict:
    spans = state.get("spans", [])
    llm_spans = [s for s in spans if s["span_type"] == "llm_call"]
    tool_spans = [s for s in spans if s["span_type"] == "tool_call"]

    total_prompt = sum(s["prompt_tokens"] for s in llm_spans)
    total_completion = sum(s["completion_tokens"] for s in llm_spans)
    total_tokens = sum(s["total_tokens"] for s in llm_spans)

    llm_time_s = round(sum(s["latency_ms"] for s in llm_spans) / 1000.0, 2)
    tool_time_s = round(sum(s["latency_ms"] for s in tool_spans) / 1000.0, 2)

    trajectory = [s["tool_name"] for s in tool_spans]
    unique_signatures = {s["call_signature"] for s in tool_spans}
    redundant_calls = len(tool_spans) - len(unique_signatures)
    ok_calls = sum(1 for s in tool_spans if s["status"] == "ok")

    task_completed = any(
        s["tool_name"] == "write_and_check_script" and s["status"] == "ok"
        for s in tool_spans
    )

    per_tool_counts: dict[str, int] = {}
    for name in trajectory:
        per_tool_counts[name] = per_tool_counts.get(name, 0) + 1

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "thread_id": state["thread_id"],
        "model": MODEL,
        "summary": {
            "llm_turns": len(llm_spans),
            "tool_calls_total": len(tool_spans),
            "tool_calls_ok": ok_calls,
            "redundant_tool_calls": redundant_calls,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_tokens,
            "llm_latency_s": llm_time_s,
            "tool_latency_s": tool_time_s,
            "total_latency_s": round(llm_time_s + tool_time_s, 2),
            "task_completed": task_completed,
        },
        "per_tool_counts": per_tool_counts,
        "trajectory": trajectory,
        "spans": spans,
    }

    model_slug = MODEL.split("/")[-1].replace(".", "_")
    trace_file = TRACES_DIR / f"trace_{model_slug}_{state['thread_id']}.json"
    trace_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["trace_file"] = str(trace_file)

    return {"report": report}


def should_continue(state: TelemetryAgentState) -> Literal["tools", "reporter"]:
    if not state["messages"][-1].get("tool_calls"):
        return "reporter"
    if state.get("steps", 0) >= 12:
        print("   [GUARDRAIL] Limite de 12 turnos atingido — gerando relatório.")
        return "reporter"
    return "tools"


builder = StateGraph(TelemetryAgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_executor_node)
builder.add_node("reporter", reporter_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", "reporter": "reporter"})
builder.add_edge("tools", "agent")
builder.add_edge("reporter", END)

telemetry_agent = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    DOC_INDEX.build()

    default_task = (
        "Inspecione os componentes de combate do workspace (`health_component.gd`, `hitbox_2d.gd`) e "
        "consulte a documentação de Tweens/Sinais no `search_godot_docs` para criar `hazard_spike_2d.gd` "
        "(estendendo `Area2D`), com dano configurável, cooldown entre impactos via Timer/Tween visual e "
        "comunicação desacoplada por `has_method(\"take_damage\")`."
    )
    user_task = " ".join(sys.argv[1:]).strip() or default_task
    thread_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    config = {"configurable": {"thread_id": thread_id}}

    initial_messages = [
        {
            "role": "system",
            "content": (
                "Você é um engenheiro especialista em Godot 4.7+ com acesso à documentação via `search_godot_docs` "
                "e às ferramentas do workspace. Consulte apenas os arquivos e tópicos necessários para a tarefa, "
                "evite chamadas repetidas com os mesmos argumentos e valide o script final com `write_and_check_script`."
            ),
        },
        {"role": "user", "content": user_task},
    ]

    final_state = telemetry_agent.invoke(
        {"messages": initial_messages, "spans": [], "steps": 0, "thread_id": thread_id, "report": {}},
        config=config,
    )

    rep = final_state["report"]
    s = rep["summary"]
    print("\n================ MÉTRICAS DE TRAJETÓRIA & TOKENS ================")
    print(f"Modelo:              {rep['model']}")
    print(f"Turnos LLM:          {s['llm_turns']}")
    print(f"Chamadas de Tools:   {s['tool_calls_total']} (OK={s['tool_calls_ok']}, Redundantes={s['redundant_tool_calls']})")
    print(f"Contagem por Tool:   {rep['per_tool_counts']}")
    print(f"Concluída:           {s['task_completed']}")
    print(f"Trajetória:          {' -> '.join(rep['trajectory'])}")
    print(f"Tokens Totais:       {s['total_tokens']} (prompt={s['prompt_tokens']}, completion={s['completion_tokens']})")
    print(f"Latência Total:      {s['total_latency_s']}s (LLM={s['llm_latency_s']}s | Tools={s['tool_latency_s']}s)")
    print(f"Trace salvo em:      {rep['trace_file']}")
