import json
import os
import subprocess
from pathlib import Path
from openai import OpenAI

# 1. Configuração do cliente apontando para o NVIDIA NIM
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ["NVIDIA_API_KEY"],
)

MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)


# 2. Implementação real da ferramenta (Tool)
def write_and_check_gdscript(filename: str, code: str) -> str:
    """Salva um script GDScript no workspace e valida com o Godot 4 headless."""
    safe_name = Path(filename).name
    if not safe_name.endswith(".gd"):
        safe_name += ".gd"

    target_path = WORKSPACE / safe_name
    target_path.write_text(code, encoding="utf-8")

    # Executa o parser do Godot 4 sem abrir janela gráfica
    cmd = [
        "godot",
        "--headless",
        "--path",
        str(WORKSPACE),
        "--script",
        f"res://{safe_name}",
        "--check-only",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    output = (proc.stdout + "\n" + proc.stderr).strip()

    has_error = (
        proc.returncode != 0
        or "SCRIPT ERROR" in output
        or "Parse Error" in output
    )

    return json.dumps(
        {
            "ok": not has_error,
            "file": str(target_path),
            "returncode": proc.returncode,
            "compiler_output": output or "Nenhum erro encontrado.",
        },
        ensure_ascii=False,
    )


# 3. Contrato JSON Schema exposto ao LLM (Tool Definition)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_and_check_gdscript",
            "description": (
                "Grava um arquivo .gd no projeto Godot 4 e executa a validação "
                "de sintaxe e tipagem estática via CLI headless."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Nome do arquivo, ex: player_controller.gd",
                    },
                    "code": {
                        "type": "string",
                        "description": "Código-fonte completo em GDScript (Godot 4.x).",
                    },
                },
                "required": ["filename", "code"],
            },
        },
    }
]


# 4. Loop Principal do Agente (ReAct / Tool-Use Loop)
def run_agent(user_prompt: str, max_turns: int = 6) -> None:
    messages = [
        {
            "role": "system",
            "content": (
                "Você é um engenheiro especialista em Godot 4 (GDScript tipado). "
                "Sempre use a ferramenta `write_and_check_gdscript` para salvar e validar "
                "o código no compilador real antes de responder. Se o compilador apontar "
                "erros, corrija o código e valide novamente."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    for turn in range(1, max_turns + 1):
        print(f"\n--- Turno {turn}/{max_turns} ---")

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=4096,
            extra_body={
                "chat_template_kwargs": {
                    "force_nonempty_content": True,
                }
            },
        )

        msg = response.choices[0].message
        messages.append(msg)

        # Se o modelo não pediu nenhuma ferramenta, ele encerrou a tarefa
        if not msg.tool_calls:
            print("\n[Resposta Final do Agente]:\n")
            print(msg.content)
            return

        # Executa cada ferramenta solicitada pelo modelo e devolve o resultado
        for tool_call in msg.tool_calls:
            fn_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            print(f"[Tool Call] {fn_name} -> arquivo: {args.get('filename')}")

            if fn_name == "write_and_check_gdscript":
                result = write_and_check_gdscript(**args)
            else:
                result = json.dumps({"error": f"Ferramenta desconhecida: {fn_name}"})

            parsed = json.loads(result)
            print(f"[Godot Check] ok={parsed['ok']} | saída: {parsed['compiler_output']}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

    print("\n[Aviso] Limite máximo de turnos atingido sem conclusão.")


if __name__ == "__main__":
    prompt = (
        "Crie um script `player_2d.gd` estendendo CharacterBody2D para Godot 4.4+ "
        "com tipagem estática estrita, movimentação horizontal, pulo duplo, gravidade "
        "e um dash com cooldown usando Timer ou delta."
    )
    run_agent(prompt)
