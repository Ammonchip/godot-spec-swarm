# Godot Spec Swarm

Sistema multi-agente em **LangGraph** para geração paralela e validação automatizada de sistemas modulares em **GDScript (Godot 4.7+)** usando compilação *headless* como *Fail-Fast Gate*.

## Arquitetura

```mermaid
flowchart LR
    A[User Request] --> B[Architect Node\nPydantic JSON]
    B -->|LangGraph Send| C1[Worker: module_a.gd]
    B -->|LangGraph Send| C2[Worker: module_b.gd]
    B -->|LangGraph Send| C3[Worker: module_c.gd]
    C1 & C2 & C3 --> D{Godot 4 Headless\n--check-only}
    D -->|Parse Error| E[Dynamic Error-Hint\nInjection]
    E --> C1
    D -->|OK| F[Aggregator Node\nPass@1 / Pass@3]
```

### Decisões de Engenharia
- **Fan-Out / Fan-In Paralelo:** O nó `Architect` decompõe o requisito em contratos desacoplados (`SystemBlueprint` via Pydantic) e dispara *workers* isolados em paralelo via `Send` + `operator.add`.
- **Isolamento de Contexto:** Cada *worker* recebe apenas sua própria especificação e comunica-se via sinais e *duck typing* (`has_method`), eliminando erros de referência cruzada em tempo de *parse*.
- **Compiler-in-the-Loop & Dynamic Error-Hint Injection:** Em vez de sobrecarregar o *system prompt* com dezenas de regras negativas, erros retornados pelo `godot --headless --check-only` acionam dicas cirúrgicas mapeadas em `COMPILER_ERROR_HINTS` apenas quando ocorrem.
- **Roteamento Híbrido de Modelos:** Suporta endpoints OpenAI-compatíveis (`NVIDIA NIM` ou servidores locais como `llama.cpp`), permitindo usar modelos leves no planejamento (`ARCHITECT_MODEL`) e modelos de maior capacidade na síntese de código (`LLM_MODEL`).

## Resultados de Avaliação (`evals/`)

Avaliado em uma bateria de 3 sistemas (7 scripts GDScript: `combat_system`, `inventory_system` e `state_machine_2d`):

| Modelo (Workers) | Porte | Pass@1 | Pass@3 | Latência Total |
| :--- | :--- | :---: | :---: | :---: |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | 120B MoE (12B ativos) | **85,7% (6/7)** | **100,0% (7/7)** | **23,33s** |
| `nvidia/nemotron-3-ultra-550b-a55b` | 550B MoE (55B ativos) | 85,7% (6/7) | 100,0% (7/7) | 46,59s |
| `poolside/laguna-xs-2.1` | 33B MoE (Coding) | 85,7% (6/7) | 85,7% (6/7) | 24,57s |
| `nvidia/nemotron-3.5-lightning-30b-a3b` | 30B MoE (~3B ativos) | 71,4% (5/7) | 85,7% (6/7) | 22,36s |
| `nvidia/nemotron-3.5-bolt-e4b` | Compacto (E4B) | 71,4% (5/7) | 85,7% (6/7) | 40,41s |

## Estrutura do Repositório

```text
godot-spec-swarm/
├── step1_single_agent.py      # Loop básico de geração e compilação
├── step2_fail_fast_gate.py    # Grafo stateful com Fail-Fast Gate e Pydantic
├── step3_parallel_swarm.py    # Swarm paralelo (Fan-Out/Fan-In) + Error-Hint Injection
├── evals/
│   ├── run_benchmark.py       # Suíte automatizada de benchmark (Pass@1 / Pass@3)
│   └── benchmark_*.md         # Histórico de iterações e comparativo entre modelos
└── workspace/
    └── project.godot          # Projeto mínimo do Godot 4 para validação headless
```

## Como Executar

```bash
# 1. Instalar dependências
uv sync

# 2. Configurar chave de API no arquivo .env
echo 'NVIDIA_API_KEY="sua-chave-aqui"' > .env

# 3. Executar o Swarm padrão
uv run --env-file .env python step3_parallel_swarm.py

# 4. Executar a suíte de benchmark com modelo customizado
LLM_MODEL="nvidia/nemotron-3.5-super-vl-120b-a12b" uv run --env-file .env python evals/run_benchmark.py
```
