# Godot Spec Swarm

Arquitetura progressiva de **Engenharia de IA Aplicada** construída com **LangGraph**, **Pydantic** e **Godot 4.7+ (Headless)** — evoluindo de um loop simples de geração de código até um agente autônomo com *Tool Calling*, *Agentic RAG Híbrido*, persistência de estado e validação de cenas (`.tscn`) em *runtime*.

## Evolução Arquitetural

| Módulo | Conceito Central | Descrição |
| :--- | :--- | :--- |
| `step1_single_agent.py` | *Compiler-in-the-Loop* | Loop básico que gera GDScript e valida sintaxe via CLI do Godot. |
| `step2_langgraph_swarm.py` | *Stateful Graph & Pydantic* | Orquestração via LangGraph com saída estruturada e *Fail-Fast Gate*. |
| `step3_parallel_swarm.py` | *Fan-Out / Fan-In Swarm* | Decomposição pelo nó `Architect`, execução paralela com `Send` + `operator.add` e *Dynamic Error-Hint Injection*. |
| `step4_tool_calling_agent.py` | *ReAct & Parallel Tool Calling* | Agente autônomo que inspeciona arquivos existentes no workspace antes de escrever e compilar novos módulos. |
| `step5_agentic_rag.py` | *Hybrid Agentic RAG* | Busca sob demanda combinando embeddings densos (NVIDIA NIM) + BM25 lexical via *Reciprocal Rank Fusion (RRF)*. |
| `step6_runtime_scene_swarm.py` | *Runtime Oracle & Checkpointing* | Persistência de sessão (`MemorySaver`) e execução real de cenas `.tscn` *headless* para validar sinais e estado em *runtime*. |

## Fluxo do Sistema (`step3` + `step5` + `step6`)

```mermaid
flowchart LR
    A[User Request] --> B[Architect / ReAct Agent]
    B -->|Tool Call| R[Hybrid RAG\nNIM Embeddings + BM25]
    B -->|LangGraph Send| W[GDScript Workers\nParalelos]
    W --> C{Godot 4 Headless\n--check-only}
    C -->|Parse Error| H[Dynamic Error-Hint\nInjection]
    H --> W
    C -->|OK| T[Runtime Scene Oracle\n.tscn Headless]
    T -->|RUNTIME_TEST_PASSED| M[(MemorySaver\nCheckpoint)]
```

## Benchmark Multi-Modelo (`evals/`)

Avaliado em uma suíte de 3 sistemas desacoplados (7 módulos GDScript: `combat_system`, `inventory_system` e `state_machine_2d`):

| Modelo (Workers) | Arquitetura / Porte | Pass@1 | Pass@3 | Latência Total |
| :--- | :--- | :---: | :---: | :---: |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | 120B MoE (12B ativos) | **85,7% (6/7)** | **100,0% (7/7)** | **23,33s** |
| `nvidia/nemotron-3-ultra-550b-a55b` | 550B MoE (55B ativos) | 85,7% (6/7) | 100,0% (7/7) | 46,59s |
| `poolside/laguna-xs-2.1` | 33B MoE (Coding) | 85,7% (6/7) | 85,7% (6/7) | 24,57s |
| `nvidia/nemotron-3.5-lightning-30b-a3b` | 30B MoE (~3B ativos) | 71,4% (5/7) | 85,7% (6/7) | 22,36s |
| `nvidia/nemotron-3.5-bolt-e4b` | Compacto (E4B) | 71,4% (5/7) | 85,7% (6/7) | 40,41s |

## Como Executar

```bash
# 1. Instalar dependências com uv
uv sync

# 2. Configurar chave de API (ou apontar LLM_BASE_URL para servidor local OpenAI-compatível)
echo 'NVIDIA_API_KEY="sua-chave-aqui"' > .env

# 3. Executar o Swarm paralelo (step3)
uv run --env-file .env python step3_parallel_swarm.py

# 4. Executar o agente com RAG híbrido (step5) e validação em runtime (step6)
uv run --env-file .env python step5_agentic_rag.py
uv run --env-file .env python step6_runtime_scene_swarm.py

# 5. Rodar a bateria de avaliação
uv run --env-file .env python evals/run_benchmark.py
```
