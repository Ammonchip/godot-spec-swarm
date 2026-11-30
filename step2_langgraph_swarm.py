import os
import json
import re
import subprocess
from pathlib import Path
from typing import Literal, TypedDict, get_origin
import textwrap

from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from pydantic import BaseModel, Field

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ["NVIDIA_API_KEY"],
)

MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)


# ==========================================
# 1. CONTRATOS DE DADOS (STRUCTURED OUTPUTS)
# ==========================================
class ArchitecturePlan(BaseModel):
    filename: str = Field(description="Nome do arquivo .gd, ex: enemy_patrol.gd")
    base_node: str = Field(description="Nó base do Godot 4, ex: CharacterBody2D")
    exported_vars: list[str] = Field(description="Lista de variáveis @export com tipos e valores realistas em pixels")
    methods: list[str] = Field(description="Métodos que serão implementados")
    edge_cases: list[str] = Field(description="Cuidados técnicos para evitar erros no Godot 4")


class CodeReview(BaseModel):
    approved: bool = Field(description="True somente se compilou sem erros E a lógica de jogo faz sentido")
    issues: list[str] = Field(default_factory=list, description="Problemas de compilação ou lógica/escala")
    fix_instructions: str = Field(description="Instruções diretas para o Coder corrigir, ou 'Nenhuma' se aprovado")


# ==========================================
# 2. ESTADO COMPARTILHADO DO GRAFO
# ==========================================
class SwarmState(TypedDict):
    user_request: str
    plan: dict
    code: str
    compiler_ok: bool
    compiler_output: str
    review: dict
    attempts: int
    max_attempts: int


def call_structured(system_prompt: str, user_prompt: str, schema: type[BaseModel]) -> BaseModel:
    """Gera JSON estruturado a partir de um molde tipado e valida com Pydantic."""
    template = {}
    list_fields = set()

    for name, info in schema.model_fields.items():
        if get_origin(info.annotation) is list:
            template[name] = ["<item 1>", "<item 2>"]
            list_fields.add(name)
        elif info.annotation is bool:
            template[name] = True
        else:
            template[name] = "<texto>"

    template_str = json.dumps(template, ensure_ascii=False, indent=2)

    messages = [
        {
            "role": "system",
            "content": (
                f"{system_prompt}\n\n"
                "Responda EXCLUSIVAMENTE com um objeto JSON preenchido com os dados reais "
                "(NÃO retorne definições de schema como 'properties' ou 'type'). "
                "Campos com colchetes devem ser arrays JSON de strings. "
                f"Siga exatamente esta estrutura:\n{template_str}"
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(2):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=2048,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            raw = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])

        try:
            data = json.loads(raw)
            if isinstance(data, dict) and "properties" in data and len(data) == 1:
                data = data["properties"]

            # Coerção defensiva: converte string delimitada em lista se necessário
            if isinstance(data, dict):
                for field in list_fields:
                    if isinstance(data.get(field), str):
                        sep = ";" if ";" in data[field] else ","
                        data[field] = [item.strip() for item in data[field].split(sep) if item.strip()]

            return schema.model_validate(data)
        except Exception as e:
            if attempt == 1:
                raise
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": f"JSON inválido para o contrato esperado ({e}). Retorne apenas o objeto JSON corrigido.",
                }
            )


# ==========================================
# 3. NÓS ESPECIALIZADOS (AGENTES & TOOLS)
# ==========================================
def planner_node(state: SwarmState) -> dict:
    print("\n[1. PLANNER] Projetando arquitetura e contratos...")
    plan = call_structured(
        system_prompt=(
            "Você é um Arquiteto de Software especializado em Godot 4.7+. "
            "Implemente ESTRITAMENTE o que o usuário pediu, sem inventar sistemas extras (como tiros, morte ou invencibilidade). "
            "Unidades 2D em pixels (gravidade ~980.0, velocidades ~200-400). "
            "Nunca redefina propriedades nativas como `velocity` em CharacterBody2D."
        ),
        user_prompt=state["user_request"],
        schema=ArchitecturePlan,
    )
    print(f"   -> Plano criado para `{plan.filename}` ({plan.base_node})")
    return {"plan": plan.model_dump(), "attempts": 0}


def coder_node(state: SwarmState) -> dict:
    attempt = state["attempts"] + 1
    print(f"\n[2. CODER] Gerando GDScript (Tentativa {attempt}/{state['max_attempts']})...")

    feedback_block = ""
    if attempt > 1:
        review_data = state.get("review") or {}
        feedback_block = (
            f"\n\nCORREÇÕES OBRIGATÓRIAS DA TENTATIVA ANTERIOR:\n"
            f"- Compilação Godot OK: {state.get('compiler_ok')}\n"
            f"- Saída do compilador Godot:\n{state.get('compiler_output', '')}\n"
            f"- Problemas apontados na revisão: {review_data.get('issues', [])}\n"
            f"- Instruções: {review_data.get('fix_instructions', 'Corrija os erros do compilador acima.')}\n"
            f"Código anterior com defeito:\n```gdscript\n{state.get('code', '')}\n```"
        )

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Você é um programador sênior de GDScript (Godot 4.7+). "
                    "Retorne APENAS o arquivo GDScript COMPLETO do início ao fim (começando obrigatoriamente com `extends ...`). "
                    "NUNCA retorne trechos parciais, diffs ou comentários como '# restante do código'. "
                    "Regras obrigatórias de sintaxe Godot 4:\n"
                    "- Use `@export var nome: Tipo = valor` (nunca `@export(Tipo)` e nunca `export var` sem `@`).\n"
                    "- Para arrays tipados, use `Array[Tipo]` (ex: `var points: Array[Vector2] = []`), NUNCA `[Tipo]`.\n"
                    "- Use tipagem estática em todas as variáveis, parâmetros e retornos."
                ),
            },
            {
                "role": "user",
                "content": f"Implemente exatamente este plano técnico:\n{state['plan']}{feedback_block}",
            },
        ],
        temperature=0.1,
        max_tokens=8192,
        extra_body={"chat_template_kwargs": {"force_nonempty_content": True}},
    )

    raw_code = response.choices[0].message.content
    # [ \t]* preserva a indentação da primeira linha para o textwrap.dedent funcionar
    match = re.search(r"```(?:gdscript|gd)?[ \t]*\r?\n(.*?)```", raw_code, re.DOTALL)
    if match:
        raw_code = match.group(1)

    raw_code = textwrap.dedent(raw_code).strip()

    return {"code": raw_code, "attempts": attempt}


def tester_node(state: SwarmState) -> dict:
    print("\n[3. TESTER] Validando no compilador headless do Godot 4...")
    if "extends " not in state["code"]:
        msg = "Erro estrutural: o código gerado não contém `extends` (arquivo incompleto/truncado)."
        print(f"   -> Compilação OK: False ({msg})")
        return {"compiler_ok": False, "compiler_output": msg}

    filename = Path(state["plan"]["filename"]).name
    if not filename.endswith(".gd"):
        filename += ".gd"

    target = WORKSPACE / filename
    target.write_text(state["code"], encoding="utf-8")

    cmd = ["godot", "--headless", "--path", str(WORKSPACE), "--script", f"res://{filename}", "--check-only"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    output = (proc.stdout + "\n" + proc.stderr).strip()

    ok = proc.returncode == 0 and "SCRIPT ERROR" not in output and "Parse Error" not in output
    print(f"   -> Compilação OK: {ok}")
    if not ok:
        print(f"   -> Erro Godot: {output}")
    return {"compiler_ok": ok, "compiler_output": output or "Sem erros de compilação."}


def reviewer_node(state: SwarmState) -> dict:
    print("\n[4. REVIEWER] Auditando compilação e qualidade de gameplay...")
    review = call_structured(
        system_prompt=(
            "Você é um Tech Lead revisando scripts GDScript para Godot 4. "
            "Aprove (`approved=True`) se `compiler_ok` for True E o código implementar os requisitos pedidos "
            "sem bugs críticos (como gravidade 9.8 em vez de ~980 em 2D, código truncado ou ausência de `move_and_slide()`). "
            "NÃO reprove por detalhes estéticos ou mecânicas extras que não foram pedidas pelo usuário."
        ),
        user_prompt=(
            f"Pedido original do usuário: {state['user_request']}\n"
            f"Plano: {state['plan']}\n"
            f"Compilador OK: {state['compiler_ok']}\n"
            f"Código gerado:\n{state['code']}"
        ),
        schema=CodeReview,
    )
    print(f"   -> Aprovado: {review.approved} | Problemas: {review.issues}")
    return {"review": review.model_dump()}


# ==========================================
# 4. ROTEAMENTO CONDICIONAL E MONTAGEM DO GRAFO
# ==========================================
def route_after_test(state: SwarmState) -> Literal["coder", "reviewer", "__end__"]:
    if state["compiler_ok"]:
        return "reviewer"
    if state["attempts"] >= state["max_attempts"]:
        print("\n[AVISO] Máximo de tentativas atingido ainda com erro de compilação.")
        return END
    print("   -> Erro de compilação detectado. Devolvendo direto ao Coder (Fail-Fast)...")
    return "coder"


def route_after_review(state: SwarmState) -> Literal["coder", "__end__"]:
    if state["review"]["approved"]:
        return END
    if state["attempts"] >= state["max_attempts"]:
        print("\n[AVISO] Máximo de tentativas atingido na revisão.")
        return END
    return "coder"


builder = StateGraph(SwarmState)
builder.add_node("planner", planner_node)
builder.add_node("coder", coder_node)
builder.add_node("tester", tester_node)
builder.add_node("reviewer", reviewer_node)

builder.add_edge(START, "planner")
builder.add_edge("planner", "coder")
builder.add_edge("coder", "tester")
builder.add_conditional_edges(
    "tester",
    route_after_test,
    {"coder": "coder", "reviewer": "reviewer", END: END},
)
builder.add_conditional_edges(
    "reviewer",
    route_after_review,
    {"coder": "coder", END: END},
)

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke(
        {
            "user_request": (
                "Crie um script `enemy_patrol_2d.gd` (CharacterBody2D) para um inimigo 2D "
                "que patrulha entre dois pontos, detecta o jogador dentro de um raio configurável, "
                "persegue o jogador e retorna à patrulha se perder o alvo."
            ),
            "max_attempts": 4,
        }
    )
    print("\n================ RESULTADO FINAL ================")
    print(f"Arquivo salvo em: workspace/{result['plan']['filename']}")
    print(f"Tentativas usadas: {result['attempts']}")
    review_info = result.get("review") or {}
    print(f"Compilação final OK: {result.get('compiler_ok')}")
    print(f"Aprovado pelo Reviewer: {review_info.get('approved', False)}")
