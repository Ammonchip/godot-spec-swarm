import hashlib
import json
import math
import operator
import os
import re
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
EMBED_MODEL = os.getenv("EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")

ROOT = Path(__file__).parent
WORKSPACE = ROOT / "workspace"
DOCS_DIR = ROOT / "docs_godot4"
CACHE_FILE = DOCS_DIR / ".embeddings_cache.json"

WORKSPACE.mkdir(exist_ok=True)
DOCS_DIR.mkdir(exist_ok=True)


# ==========================================
# 1. BASE DE CONHECIMENTO GODOT 4.7+ (SEED)
# ==========================================
SEED_DOCS: dict[str, str] = {
    "character_body_2d.md": """# CharacterBody2D (Godot 4.7+)

## Movimento e Colisão com move_and_slide
No Godot 4, `CharacterBody2D.move_and_slide()` não recebe argumentos. Ele utiliza diretamente as propriedades nativas `velocity` (Vector2) e `up_direction` (padrão `Vector2.UP`).
- Nunca redeclare `var velocity` no script; utilize a propriedade herdada.
- Para plataformas e rampas, configure `floor_snap_length = 8.0` e `floor_max_angle = deg_to_rad(45.0)` em `_ready()`.
- Use `is_on_floor()`, `is_on_wall()` e `get_wall_normal()` somente após chamar `move_and_slide()`.

## Coyote Time e Jump Buffer
Para controles responsivos em jogos 2D, evite `yield` (removido no Godot 4). Utilize contadores de tempo decrementados em `_physics_process(delta: float)` ou `SceneTreeTimer`:
- `coyote_timer = maxf(0.0, coyote_timer - delta)`
- `jump_buffer_timer = maxf(0.0, jump_buffer_timer - delta)`
""",
    "tweens_and_timers.md": """# Tweens e Timers no Godot 4

## Criação de Tweens Procedurais
No Godot 4, `Tween` não é mais um nó adicionado à árvore; ele é criado via `create_tween()`:
```gdscript
var tween: Tween = create_tween()
tween.set_trans(Tween.TRANS_QUAD).set_ease(Tween.EASE_OUT)
tween.tween_property(self, "modulate:a", 0.0, 0.25)
await tween.finished
```
Para animações paralelas no mesmo tween, encadeie `.set_parallel(true)` antes das chamadas `tween_property()`.

## Timers Assíncronos sem Nós Extras
Para intervalos curtos como cooldown de dash ou invencibilidade (i-frames):
```gdscript
await get_tree().create_timer(0.2).timeout
```
Nunca use `yield(..., "timeout")`, pois causa erro de parse no Godot 4.
""",
    "signals_and_decoupling.md": """# Sinais e Desacoplamento em GDScript 4

## Sintaxe de Conexão e Emissão
No Godot 4, sinais são objetos de primeira classe (`Signal`):
- Conectar: `health_component.died.connect(_on_died)`
- Desconectar: `health_component.died.disconnect(_on_died)`
- Emitir com argumentos: `damaged.emit(amount, current_health)`
Nunca use a sintaxe antiga `connect("died", self, "_on_died")`.

## Duck Typing Seguro Entre Módulos
Para evitar dependências circulares ou erros de tipo quando scripts são validados isoladamente:
- Tipar referências externas como `Node`, `Area2D` ou `Resource`.
- Verificar capacidades antes de invocar:
```gdscript
if target != null and target.has_method("take_damage"):
    target.call("take_damage", damage)
```
""",
}


def ensure_seed_docs() -> None:
    for filename, content in SEED_DOCS.items():
        path = DOCS_DIR / filename
        if not path.exists():
            path.write_text(content.strip() + "\n", encoding="utf-8")


# ==========================================
# 2. ÍNDICE HÍBRIDO (NIM EMBEDDINGS + BM25 + RRF)
# ==========================================
def _tokenize(text: str) -> list[str]:
    """Tokeniza preservando underscores (ex: move_and_slide, is_on_floor)."""
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def _embed_texts(texts: list[str], input_type: str) -> list[list[float]]:
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
        encoding_format="float",
        extra_body={"input_type": input_type, "truncate": "END"},
    )
    return [item.embedding for item in resp.data]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class HybridDocIndex:
    def __init__(self, docs_dir: Path, cache_path: Path) -> None:
        self.docs_dir = docs_dir
        self.cache_path = cache_path
        self.chunks: list[dict] = []
        self.doc_freqs: dict[str, int] = {}
        self.avg_doc_len: float = 0.0

    def build(self) -> None:
        ensure_seed_docs()
        raw_chunks: list[dict] = []

        for md_file in sorted(self.docs_dir.glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            sections = re.split(r"(?=^## )", text, flags=re.MULTILINE)
            for sec in sections:
                clean = sec.strip()
                if not clean:
                    continue
                chunk_id = hashlib.sha256(f"{md_file.name}:{clean}".encode()).hexdigest()[:16]
                raw_chunks.append(
                    {
                        "id": chunk_id,
                        "source": md_file.name,
                        "content": clean,
                        "tokens": _tokenize(clean),
                    }
                )

        cache: dict[str, list[float]] = {}
        if self.cache_path.exists():
            cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

        missing = [c for c in raw_chunks if c["id"] not in cache]
        if missing:
            print(f"[RAG INDEX] Gerando embeddings via NIM para {len(missing)} chunks...")
            vectors = _embed_texts([c["content"] for c in missing], input_type="passage")
            for chunk, vec in zip(missing, vectors):
                cache[chunk["id"]] = vec
            self.cache_path.write_text(json.dumps(cache), encoding="utf-8")

        for c in raw_chunks:
            c["embedding"] = cache[c["id"]]

        self.chunks = raw_chunks
        total_len = sum(len(c["tokens"]) for c in self.chunks)
        self.avg_doc_len = (total_len / len(self.chunks)) if self.chunks else 1.0

        self.doc_freqs = {}
        for c in self.chunks:
            for tok in set(c["tokens"]):
                self.doc_freqs[tok] = self.doc_freqs.get(tok, 0) + 1

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
        q_tokens = _tokenize(query)
        n_docs = len(self.chunks)
        scores: dict[str, float] = {}

        for c in self.chunks:
            doc_len = len(c["tokens"])
            tf_map: dict[str, int] = {}
            for t in c["tokens"]:
                tf_map[t] = tf_map.get(t, 0) + 1

            score = 0.0
            for qt in q_tokens:
                if qt not in tf_map:
                    continue
                df = self.doc_freqs.get(qt, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                tf = tf_map[qt]
                denom = tf + k1 * (1.0 - b + b * (doc_len / self.avg_doc_len))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            scores[c["id"]] = score
        return scores

    def search(self, query: str, top_k: int = 3, rrf_k: int = 60) -> list[dict]:
        q_vec = _embed_texts([query], input_type="query")[0]

        dense_ranked = sorted(
            self.chunks,
            key=lambda c: _cosine_similarity(q_vec, c["embedding"]),
            reverse=True,
        )
        bm25_map = self._bm25_scores(query)
        sparse_ranked = sorted(self.chunks, key=lambda c: bm25_map[c["id"]], reverse=True)

        rrf_scores: dict[str, float] = {}
        for rank, c in enumerate(dense_ranked, start=1):
            rrf_scores[c["id"]] = rrf_scores.get(c["id"], 0.0) + 1.0 / (rrf_k + rank)
        for rank, c in enumerate(sparse_ranked, start=1):
            rrf_scores[c["id"]] = rrf_scores.get(c["id"], 0.0) + 1.0 / (rrf_k + rank)

        fused = sorted(self.chunks, key=lambda c: rrf_scores[c["id"]], reverse=True)[:top_k]
        return [
            {
                "source": c["source"],
                "rrf_score": round(rrf_scores[c["id"]], 4),
                "content": c["content"],
            }
            for c in fused
        ]


DOC_INDEX = HybridDocIndex(DOCS_DIR, CACHE_FILE)


# ==========================================
# 3. FERRAMENTAS DO AGENTE (RAG + WORKSPACE)
# ==========================================
def search_godot_docs(query: str, top_k: int = 2) -> str:
    """Busca híbrida (semântica + BM25) na documentação curada do Godot 4.7+."""
    results = DOC_INDEX.search(query=query, top_k=top_k)
    formatted = [
        f"--- Fonte: {r['source']} (RRF={r['rrf_score']}) ---\n{r['content']}"
        for r in results
    ]
    return "\n\n".join(formatted)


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
            "description": (
                "Consulta a documentação técnica do Godot 4.7+ via busca híbrida (embeddings + BM25) "
                "para verificar assinaturas de CharacterBody2D, Tween, Timer, sinais e duck typing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Termos técnicos ou métodos do Godot 4 a consultar"},
                    "top_k": {"type": "integer", "description": "Número de trechos a retornar (padrão 2)"},
                },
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
            "description": "Lê o conteúdo de um script existente no workspace.",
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
            "description": "Salva um script GDScript no workspace e valida a compilação com Godot 4 headless.",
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
# 4. GRAFO AGÊNTICO REACT
# ==========================================
class AgentState(TypedDict):
    messages: Annotated[list[dict], operator.add]
    steps: int


def agent_node(state: AgentState) -> dict:
    step = state.get("steps", 0) + 1
    print(f"\n[AGENT - Passo {step}] Raciocinando...")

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
        print(f"   -> Ferramentas chamadas: {[tc.function.name for tc in msg.tool_calls]}")
    else:
        print("   -> Resposta final pronta.")

    return {"messages": [assistant_msg], "steps": step}


def tool_executor_node(state: AgentState) -> dict:
    last_msg = state["messages"][-1]
    tool_messages = []

    for tc in last_msg.get("tool_calls", []):
        fn_name = tc["function"]["name"]
        raw_args = tc["function"]["arguments"]
        try:
            args = json.loads(raw_args) if raw_args else {}
            print(f"   [TOOL:{fn_name}] args={args}")
            fn = TOOL_REGISTRY.get(fn_name)
            result = fn(**args) if fn else f"Erro: ferramenta '{fn_name}' inexistente."
        except Exception as e:
            result = f"Erro ao executar '{fn_name}': {e}"

        lines = [ln.strip() for ln in result.splitlines() if ln.strip()]
        preview = " | ".join(lines[:2])
        print(f"      <- {preview[:140]}")
        tool_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

    return {"messages": tool_messages}


def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    if state.get("steps", 0) >= 12:
        print("   [GUARDRAIL] Limite de passos atingido.")
        return END
    if state["messages"][-1].get("tool_calls"):
        return "tools"
    return END


builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_executor_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")
agentic_rag = builder.compile()


if __name__ == "__main__":
    DOC_INDEX.build()
    initial_messages = [
        {
            "role": "system",
            "content": (
                "Você é um engenheiro especialista em Godot 4.7+ com acesso à documentação via `search_godot_docs` "
                "e às ferramentas do workspace. Leia apenas os arquivos do workspace diretamente relacionados à tarefa "
                "(ex: `health_component.gd`), consulte `search_godot_docs` para APIs do Godot 4.7+ e valide com "
                "`write_and_check_script`. Lembre-se de passar `delta: float` explicitamente para funções auxiliares "
                "chamadas dentro de `_physics_process`."
            ),
        },
        {
            "role": "user",
            "content": (
                "Consulte a documentação do Godot 4 sobre CharacterBody2D, tweens e sinais, e crie um script "
                "`platformer_controller_2d.gd` com coyote time, jump buffer, dash com efeito visual de fade via Tween "
                "e integração desacoplada com componentes de vida do workspace."
            ),
        },
    ]

    final_state = agentic_rag.invoke({"messages": initial_messages, "steps": 0})
    print("\n================ RESPOSTA FINAL ================\n")
    print(final_state["messages"][-1]["content"])
