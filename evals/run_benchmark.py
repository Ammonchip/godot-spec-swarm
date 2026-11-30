import json
import sys
import time
from pathlib import Path

# Permite importar o swarm da raiz do projeto
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from step3_parallel_swarm import swarm

EVAL_DATASET = [
    {
        "id": "combat_system",
        "prompt": (
            "Crie um sistema modular de combate 2D para Godot 4 com: "
            "1) `health_component.gd` (Node) com vida máxima, dano, cura e sinais `damaged` e `died`; "
            "2) `hitbox_2d.gd` (Area2D) com dano exportado; "
            "3) `hurtbox_2d.gd` (Area2D) que repassa dano via método/sinal."
        ),
    },
    {
        "id": "inventory_system",
        "prompt": (
            "Crie um sistema de inventário 2D para Godot 4 com: "
            "1) `item_data.gd` (Resource) com nome, descrição e quantidade máxima de pilha; "
            "2) `inventory_component.gd` (Node) com array tipado, adicionar/remover itens e sinal `inventory_updated`."
        ),
    },
    {
        "id": "state_machine_2d",
        "prompt": (
            "Crie uma máquina de estados finitos para Godot 4 com: "
            "1) `state.gd` (Node) como classe base com métodos virtuais `enter()`, `exit()` e `physics_update(delta: float)`; "
            "2) `state_machine.gd` (Node) que gerencia transições entre estados filhos."
        ),
    },
]


def run_evals() -> None:
    report_rows = []
    total_files = 0
    total_passed = 0
    total_pass_at_1 = 0

    for case in EVAL_DATASET:
        print(f"\n>>> Rodando Eval: {case['id']} <<<")
        t0 = time.perf_counter()
        out = swarm.invoke({"user_request": case["prompt"], "results": []})
        elapsed = time.perf_counter() - t0

        results = out["results"]
        n_files = len(results)
        n_passed = sum(1 for r in results if r["ok"])
        n_pass1 = sum(1 for r in results if r["ok"] and r["attempts"] == 1)

        total_files += n_files
        total_passed += n_passed
        total_pass_at_1 += n_pass1

        report_rows.append(
            {
                "id": case["id"],
                "files": f"{n_passed}/{n_files}",
                "pass_at_1": f"{n_pass1}/{n_files}",
                "latency_s": round(elapsed, 2),
                "details": results,
            }
        )

    pass_rate = (total_passed / total_files * 100) if total_files else 0.0
    pass1_rate = (total_pass_at_1 / total_files * 100) if total_files else 0.0

    md = [
        "# Benchmark Report — Godot Spec Swarm",
        "",
        f"- **Módulos avaliados:** {total_files}",
        f"- **Taxa de Compilação Final (Pass@3):** {total_passed}/{total_files} ({pass_rate:.1f}%)",
        f"- **Taxa no Primeiro Passe (Pass@1):** {total_pass_at_1}/{total_files} ({pass1_rate:.1f}%)",
        "",
        "| Caso de Teste | Compilados | Pass@1 | Latência (s) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in report_rows:
        md.append(f"| `{r['id']}` | {r['files']} | {r['pass_at_1']} | {r['latency_s']}s |")

    report_path = ROOT / "evals" / "benchmark_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    (ROOT / "evals" / "results.json").write_text(json.dumps(report_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ RESUMO DO BENCHMARK ================")
    print("\n".join(md[2:]))
    print(f"\nRelatório salvo em: {report_path}")


if __name__ == "__main__":
    run_evals()
