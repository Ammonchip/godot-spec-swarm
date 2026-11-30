import json
import operator
import os
import re
import subprocess
import textwrap
import time
from pathlib import Path
from typing import Annotated, TypedDict, get_origin

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from openai import OpenAI
from pydantic import BaseModel, Field

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
    api_key=os.getenv("NVIDIA_API_KEY", "local"),
    timeout=120.0,
    max_retries=1,
)
MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
ARCHITECT_MODEL = os.getenv("ARCHITECT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)


# ==========================================
# 1. CONTRATOS DE DADOS
# ==========================================
class FileSpec(BaseModel):
    filename: str = Field(description="Nome do arquivo .gd, ex: health_component.gd")
    class_name_gd: str = Field(description="Nome para class_name no GDScript, ex: HealthComponent")
    base_node: str = Field(description="Nó base do Godot 4, ex: Node, Area2D, CharacterBody2D")
    responsibilities: list[str] = Field(description="Sinais, métodos e variáveis @export deste arquivo")


class SystemBlueprint(BaseModel):
    system_name: str
    files: list[FileSpec] = Field(description="Lista de 2 a 4 scripts independentes que compõem o sistema")


class SwarmState(TypedDict):
    user_request: str
    blueprint: dict
    # Reducer `operator.add` acumula os resultados de todos os workers paralelos
    results: Annotated[list[dict], operator.add]


class WorkerInput(TypedDict):
    spec: dict
    system_context: str
    max_attempts: int


# ==========================================
# 2. HELPER DE SAÍDA ESTRUTURADA
# ==========================================
def _build_template(model_cls: type[BaseModel]) -> dict:
    """Monta recursivamente um exemplo JSON limpo a partir de modelos Pydantic."""
    template = {}
    for name, info in model_cls.model_fields.items():
        ann = info.annotation
        origin = get_origin(ann)
        if origin is list:
            inner = ann.__args__[0] if getattr(ann, "__args__", None) else str
            if isinstance(inner, type) and issubclass(inner, BaseModel):
                template[name] = [_build_template(inner)]
            else:
                template[name] = ["<item 1>", "<item 2>"]
        elif isinstance(ann, type) and issubclass(ann, BaseModel):
            template[name] = _build_template(ann)
        elif ann is bool:
            template[name] = True
        else:
            template[name] = "<texto>"
    return template


def _build_extra_body(model_name: str) -> dict | None:
    if any(tag in model_name.lower() for tag in ("nemotron", "qwen3", "mistral-large-4", "kimi", "glm-5")):
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return None


def call_structured(system_prompt: str, user_prompt: str, schema: type[BaseModel]) -> BaseModel:
    template_str = json.dumps(_build_template(schema), ensure_ascii=False, indent=2)
    messages = [
        {
            "role": "system",
            "content": (
                f"{system_prompt}\n\n"
                "Responda EXCLUSIVAMENTE com um objeto JSON preenchido com os dados reais "
                "(NÃO retorne '$defs', 'properties' ou 'type'). "
                f"Siga exatamente esta estrutura:\n{template_str}"
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=ARCHITECT_MODEL,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=4096,
                extra_body=_build_extra_body(ARCHITECT_MODEL),
            )
            raw = (response.choices[0].message.content or "").strip()
            if raw.startswith("```"):
                lines = raw.splitlines()
                raw = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
            data = json.loads(raw)
            return schema.model_validate(data)
        except Exception as e:
            if attempt == 1:
                raise
            time.sleep(2)


# ==========================================
# 3. NÓ ARCHITECT (PLANEJADOR DO SWARM)
# ==========================================
def architect_node(state: SwarmState) -> dict:
    print("\n[ARCHITECT] Decompondo sistema em módulos independentes...")
    blueprint = call_structured(
        system_prompt=(
            "Você é um Arquiteto de Jogos em Godot 4.7+. "
            "Quebre o pedido em 2 a 3 scripts GDScript desacoplados que se comunicam via sinais e duck typing.\n"
            "Regras obrigatórias para as especificações (`responsibilities`):\n"
            "- NUNCA peça variáveis @export com nomes nativos de nós do Godot (`collision_layer`, `collision_mask`, `velocity`, `position`).\n"
            "- NUNCA referencie o `class_name` de um módulo dentro da especificação de outro módulo; use tipos nativos (`Node`, `Area2D`, `Resource`) e `has_method()`."
        ),
        user_prompt=state["user_request"],
        schema=SystemBlueprint,
    )
    nomes = [f.filename for f in blueprint.files]
    print(f"   -> Sistema `{blueprint.system_name}` dividido em {len(nomes)} workers: {nomes}")
    return {"blueprint": blueprint.model_dump()}


# ==========================================
# 4. FAN-OUT: DISPARA OS WORKERS EM PARALELO
# ==========================================
def fan_out_workers(state: SwarmState) -> list[Send]:
    files = state["blueprint"]["files"]
    context = f"Sistema: {state['blueprint']['system_name']} (módulo isolado via sinais e duck typing)"
    return [
        Send("gdscript_worker", {"spec": file_spec, "system_context": context, "max_attempts": 3})
        for file_spec in files
    ]


# ==========================================
# 5. WORKER AUTÔNOMO (CODER + COMPILER LOOP)
# ==========================================
COMPILER_ERROR_HINTS: dict[str, str] = {
    "inferred from a Variant value": (
        "Substitua `:=` por anotação de tipo explícita (`var nome: Tipo = ...` ou `var nome: Variant = ...`) "
        "sempre que o valor vier de `.get()`, `.call()`, dicionários ou métodos dinâmicos."
    ),
    'Expected "in" or ":" after "for"': (
        "GDScript não aceita `enumerate()`, desempacotamento (`for i, item in ...`) nem `for (var i = 0; ...)`. "
        "Reescreva o laço usando `range()`:\n"
        "Errado: `for i, item in items:`\n"
        "Certo:\n"
        "for i: int in range(items.size()):\n"
        "    var item: Resource = items[i]"
    ),
    'Invalid argument for "connect()"': (
        "No Godot 4, conecte sinais usando `nome_do_sinal.connect(metodo)` (ex: `area_entered.connect(_on_area_entered)`), "
        "nunca `connect(\"sinal\", self, \"metodo\")`."
    ),
    'Expected type specifier after "is"': (
        "No Godot 4, `is` serve apenas para checar classes/tipos. Para nulo, use `== null` ou `!= null`."
    ),
    "redefined (original in native class": (
        "Remova a declaração `var` ou `@export var` da propriedade citada, pois ela já existe na classe nativa herdada."
    ),
    'Too many arguments for "has_method()"': (
    "`has_method` é um método do objeto e recebe APENAS 1 argumento: escreva `obj.has_method(\"metodo\")`, "
    "NUNCA `has_method(obj, \"metodo\")`."
    ),
    "Expected parameter name": (
        "Em GDScript, parâmetros de função não usam `var` nem palavras reservadas (`class`, `func`, `export`). "
        "Em scripts `Resource`, prefira declarar `@export var` com valores padrão no corpo da classe sem parâmetros em `_init()`."
    ),
    'No constructor of "Array" matches the signature "Array(int)"': (
        "GDScript não possui construtor `Array(tamanho)`. Inicialize o array vazio (`var items: Array[Resource] = []`) "
        "e use `items.resize(tamanho)` dentro de `_ready()`."
    ),
    'found ":" instead': (
        "Anotações `: Tipo` em GDScript só são permitidas logo após `var`, `const` ou parâmetros de função. "
        "Nunca escreva `self.propriedade: Tipo = valor` (use `self.propriedade = valor`) e evite sintaxe de slice/dicionário Python."
    ),
    "Assignment is not allowed inside an expression": (
        "GDScript não suporta walrus operator (`:=` dentro de `if`) nem atribuição dentro de condições. "
        "Declare a variável em uma linha separada antes do `if` e use `==` para comparações."
    ),
    'found "Identifier" instead': (
        "GDScript não suporta list comprehensions estilo Python (`[x for x in lista]`) nem sintaxe inline complexa. "
        "Substitua por um laço `for` tradicional dando `.append()` em um array."
    ),
}


def extract_targeted_hints(compiler_output: str) -> str:
    hints = [hint for pattern, hint in COMPILER_ERROR_HINTS.items() if pattern in compiler_output]
    if not hints:
        return ""
    formatted = "\n".join(f"- {h}" for h in hints)
    return f"\nDICAS ESPECÍFICAS PARA CORRIGIR ESTE ERRO DO GODOT 4:\n{formatted}\n"

def gdscript_worker(state: WorkerInput) -> dict:
    spec = state["spec"]
    filename = Path(spec["filename"]).name
    if not filename.endswith(".gd"):
        filename += ".gd"

    compiler_output = ""
    code = ""
    ok = False

    for attempt in range(1, state["max_attempts"] + 1):
        print(f"   [Worker:{filename}] Gerando e validando (tentativa {attempt}/{state['max_attempts']})...")

        error_feedback = ""
        if attempt > 1:
            hints_block = extract_targeted_hints(compiler_output)
            prev_code = f"\nCódigo anterior:\n```gdscript\n{code}\n```" if code else ""
            error_feedback = (
                f"\n\nERRO DO COMPILADOR GODOT NA TENTATIVA ANTERIOR:\n{compiler_output}"
                f"{hints_block}{prev_code}"
            )

        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Você é um engenheiro especialista em GDScript (Godot 4.7+). "
                            "Retorne APENAS o arquivo GDScript completo começando com `class_name` e `extends`.\n"
                            "Regras centrais obrigatórias:\n"
                            "1. `class_name` deve aparecer apenas uma vez na linha 1 (classes internas usam `class Nome:`).\n"
                            "2. Nunca use tipos customizados externos (ex: `HealthComponent`, `Hitbox2D`, `ItemData`); "
                            "use tipos nativos (`Node`, `Area2D`, `Resource`) chamando `obj.has_method(\"nome\")` com 1 argumento (nunca `has_method(obj, \"nome\")`).\n"
                            "3. Use `@export var nome: Tipo = valor` e `Array[Tipo]` para arrays tipados.\n"
                            "4. Use `await get_tree().create_timer(t).timeout` (nunca `yield`) e ternário `a if cond else b` (nunca `? :`).\n"
                            "5. Não redeclare propriedades nativas dos nós (`velocity`, `position`, `collision_layer`, `collision_mask`)."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Contexto: {state['system_context']}\nEspecificação: {spec}{error_feedback}",
                    },
                ],
                temperature=0.1,
                max_tokens=8192,
                extra_body=_build_extra_body(MODEL)
            )
        except Exception as e:
            compiler_output = f"Erro de conexão/timeout na API: {e}"
            time.sleep(2)
            continue

        raw = resp.choices[0].message.content
        match = re.search(r"```(?:gdscript|gd)?[ \t]*\r?\n(.*?)```", raw, re.DOTALL)
        if match:
            raw = match.group(1)
        code = textwrap.dedent(raw).strip()

        if "extends " not in code:
            compiler_output = "Arquivo truncado: ausente declaração `extends`."
            continue

        target = WORKSPACE / filename
        target.write_text(code, encoding="utf-8")

        proc = subprocess.run(
            ["godot", "--headless", "--path", str(WORKSPACE), "--script", f"res://{filename}", "--check-only"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        raw_out = (proc.stdout + "\n" + proc.stderr).strip()
        lines = [line for line in raw_out.splitlines() if not line.startswith("Godot Engine v")]
        compiler_output = "\n".join(lines).strip()
        ok = proc.returncode == 0 and "SCRIPT ERROR" not in compiler_output and "Parse Error" not in compiler_output

        if ok:
            print(f"   [Worker:{filename}] Compilado com sucesso na tentativa {attempt}!")
            break

    return {
        "results": [
            {
                "filename": filename,
                "ok": ok,
                "attempts": attempt,
                "error": "" if ok else compiler_output,
            }
        ]
    }


# ==========================================
# 6. FAN-IN: SÍNTESE E MÉTRICAS DO SWARM
# ==========================================
def aggregator_node(state: SwarmState) -> dict:
    results = state["results"]
    passed = sum(1 for r in results if r["ok"])
    pass_at_1 = sum(1 for r in results if r["ok"] and r["attempts"] == 1)
    total = len(results)

    print("\n================ RELATÓRIO DO SWARM ================")
    for r in results:
        first_err = r["error"].splitlines()[0] if r["error"] else ""
        status = "OK" if r["ok"] else f"FALHOU ({first_err})"
        print(f" - {r['filename']}: {status} | tentativas: {r['attempts']}")
    print(f"Taxa de compilação: {passed}/{total} | Pass@1: {pass_at_1}/{total}")
    return {}


builder = StateGraph(SwarmState)
builder.add_node("architect", architect_node)
builder.add_node("gdscript_worker", gdscript_worker)
builder.add_node("aggregator", aggregator_node)

builder.add_edge(START, "architect")
builder.add_conditional_edges("architect", fan_out_workers, ["gdscript_worker"])
builder.add_edge("gdscript_worker", "aggregator")
builder.add_edge("aggregator", END)

swarm = builder.compile()


if __name__ == "__main__":
    t0 = time.perf_counter()
    out = swarm.invoke(
        {
            "user_request": (
                "Crie um sistema modular de combate 2D para Godot 4 composto por: "
                "1) um componente de vida (`health_component.gd`, Node) com vida máxima, dano, cura e sinais `damaged` e `died`; "
                "2) uma hitbox (`hitbox_2d.gd`, Area2D) que aplica dano; e "
                "3) uma hurtbox (`hurtbox_2d.gd`, Area2D) que recebe o impacto e repassa para o HealthComponent."
            ),
            "results": [],
        }
    )
    print(f"Tempo total de execução paralela: {time.perf_counter() - t0:.2f}s")
