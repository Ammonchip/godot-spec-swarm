# Godot Spec Swarm — Guia de Arquitetura em Engenharia de IA Aplicada

> **Repositório de Referência & Portfólio:** Evolução prática de arquiteturas agênticas usando **LangGraph**, **Pydantic**, **Agentic RAG Híbrido (NIM Embeddings + BM25 + RRF)**, **Telemetria de Trajetória** e **Godot 4.7+ Headless** como oráculo determinístico de compilação e execução em *runtime*.

---

## 1. Mapa Visual da Evolução (`step1` $\rightarrow$ `step8`)

O GitHub renderiza diagramas **Mermaid** nativamente dentro do `README.md`. Para explorar os grafos interativamente no VS Code ou navegador, você também pode usar a extensão **Markdown Preview Mermaid Support** ou o **Mermaid Live Editor** (`mermaid.live`), além do método `graph.get_graph().draw_mermaid()` nativo do LangGraph.

```mermaid
flowchart TD
    S1["<b>Step 1: Single-Agent Loop</b><br/>Prompt linear + CLI Godot --check-only"]
    S2["<b>Step 2: Stateful Graph + Pydantic</b><br/>Máquina de estados LangGraph + Fail-Fast Gate"]
    S3["<b>Step 3: Fan-Out / Fan-In Swarm</b><br/>Architect + Workers paralelos (Send) + Dynamic Hints"]
    S4["<b>Step 4: ReAct Tool Calling</b><br/>Autonomia para listar, ler e compilar scripts"]
    S5["<b>Step 5: Hybrid Agentic RAG</b><br/>NIM Embeddings + BM25 Lexical + RRF"]
    S6["<b>Step 6: Runtime Scene Oracle</b><br/>MemorySaver Checkpoints + Validação .tscn headless"]
    S7["<b>Step 7: Playable 2D Demo</b><br/>Geração procedural de fase + Smoke Test"]
    S8["<b>Step 8: Trajectory Telemetry</b><br/>Spans por turno, custo de tokens e eficiência A/B"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8
```

---

## 2. Arquitetura Completa do Sistema

O projeto combina **orquestração determinística** (Python + LangGraph + Godot CLI) com **raciocínio probabilístico** (LLMs via API compatível com OpenAI):

```mermaid
flowchart LR
    User([Pedido do Usuário]) --> Agent[<b>Agent Node</b><br/>Raciocínio & Planejamento]

    Agent -->|1. Planejamento Paralelo| FanOut{LangGraph Send<br/>Fan-Out / Fan-In}
    FanOut --> W1[Worker 1]
    FanOut --> W2[Worker N]

    Agent -->|2. Tool Calling ReAct| Tools{Tool Executor}
    Tools -->|Busca Híbrida| RAG[(Hybrid Index<br/>NIM Dense + BM25 + RRF)]
    Tools -->|Inspeção| FS[(Workspace<br/>.gd / .tscn)]
    Tools -->|Validação| Godot{Godot 4.7+ Headless}

    Godot -->|Sintaxe| Check[--check-only<br/>+ Dynamic Error Hints]
    Godot -->|Comportamento| Runtime[Cena .tscn em Runtime<br/>Asserts & Sinais]

    Check -->|Erro| Agent
    Runtime -->|RUNTIME_TEST_PASSED| Telemetry[<b>Reporter & MemorySaver</b><br/>Spans JSON + Checkpoints]
    W1 & W2 --> Telemetry
```

---

## 3. Guia Conceitual de Consulta Rápida (`step1` a `step8`)

| Etapa | Arquivo | Conceito de Agentic AI | Analogia em Engenharia de Sistemas | Problema Resolvido |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `step1_single_agent.py` | **Verification-in-the-Loop** | *Compiler-driven retry loop* | Impede que a LLM entregue código com erros de sintaxe, usando o compilador real como juiz. |
| **2** | `step2_langgraph_swarm.py` | **Finite State Machine & Structured Outputs** | *Typed Struct + Schema Validation* | Substitui `while/if` frágeis por um grafo LangGraph tipado (`TypedDict`) e contratos JSON via **Pydantic**. |
| **3** | `step3_parallel_swarm.py` | **Map-Reduce (`Send`) & Context Isolation** | `fork()` / *Worker Threads* + `join()` | Quebra sistemas multi-arquivo em workers isolados rodando em paralelo e injeta dicas cirúrgicas (`COMPILER_ERROR_HINTS`) apenas sob erro. |
| **4** | `step4_tool_calling_agent.py` | **ReAct Loop & Parallel Tool Calling** | *Syscalls* sob demanda | Dá autonomia ao agente para listar e ler scripts existentes no disco antes de escrever código integrado aos sinais reais. |
| **5** | `step5_agentic_rag.py` | **Hybrid Agentic RAG (Dense + Sparse + RRF)** | Índice invertido + busca vetorial | Combina embeddings semânticos (NVIDIA NIM) com **BM25** (preservando identificadores como `move_and_slide`) fundidos via *Reciprocal Rank Fusion*. |
| **6** | `step6_runtime_scene_swarm.py` | **Checkpointing & Behavioral Oracle** | *Snapshot* de estado + Teste E2E | Persiste o estado por `thread_id` (`MemorySaver`) e valida sinais e redução de HP em cenas `.tscn` reais em *runtime*. |
| **7** | `step7_playable_demo_agent.py` | **Procedural Scene Generation & Smoke Testing** | *Builder Pattern* + CI Smoke Test | Separa estrutura mínima `.tscn` de construção procedural em GDScript, permitindo validação automatizada (`--smoke-test`) e execução jogável. |
| **8** | `step8_trajectory_telemetry.py` | **Span Observability & Trajectory Evals** | *Distributed Tracing* (OpenTelemetry) | Registra latência segmentada (LLM vs. Tools), tokens por turno e redundância de chamadas em `evals/traces/*.json`. |

---

## 4. Benchmarks e Resultados Empíricos

### 4.1. Benchmark Multi-Modelo (`evals/run_benchmark.py` — 3 Sistemas / 7 Scripts)

Avaliação padronizada sobre `combat_system`, `inventory_system` e `state_machine_2d` medindo compilação de primeira (**Pass@1**), após até 3 tentativas (**Pass@3**) e latência total:

| Modelo (Workers) | Arquitetura / Porte | Pass@1 | Pass@3 | Latência Total |
| :--- | :--- | :---: | :---: | :---: |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | 120B MoE (12B ativos) | **85,7% (6/7)** | **100,0% (7/7)** | **23,33s** |
| `nvidia/nemotron-3-ultra-550b-a55b` | 550B MoE (55B ativos) | 85,7% (6/7) | 100,0% (7/7) | 46,59s |
| `poolside/laguna-xs-2.1` | 33B MoE (Coding) | 85,7% (6/7) | 85,7% (6/7) | 24,57s |
| `nvidia/nemotron-3.5-lightning-30b-a3b` | 30B MoE (~3B ativos) | 71,4% (5/7) | 85,7% (6/7) | 22,36s |
| `nvidia/nemotron-3.5-bolt-e4b` | Compacto (E4B) | 71,4% (5/7) | 85,7% (6/7) | 40,41s |

### 4.2. Comparativo A/B de Trajetória e Tokens (`step8_trajectory_telemetry.py`)

Execução isolada (workspace limpo) criando e compilando `hazard_spike_2d.gd` via loop ReAct + Hybrid RAG:

| Métrica de Trajetória | `nemotron-3.5-super-vl-120b-a12b` | `nemotron-3.5-lightning-30b-a3b` | Impacto / Observação |
| :--- | :---: | :---: | :--- |
| **Tarefa Concluída** | `True` (Pass@1) | `True` (Pass@2) | O `30B` falhou no turno 8 e autocorrigiu no turno 9 |
| **Turnos LLM** | **5 turnos** | 10 turnos | **-50% turnos** no modelo 120B |
| **Chamadas de Tools** | 8 (agrupadas em paralelo) | 9 (1 por turno) | Batching evita crescimento quadrático do prompt |
| **Tokens de Entrada (`prompt`)** | **9.215 tokens** | 21.891 tokens | **-57,9% tokens de contexto** no 120B |
| **Tokens Gerados (`completion`)** | **1.512 tokens** | 1.642 tokens | Volume de código semelhante |
| **Tokens Totais** | **10.727 tokens** | 23.533 tokens | **-54,4% custo total** no 120B |
| **Latência Total** | **13,81s** (LLM: 12,72s \| Tools: 1,09s) | 24,66s (LLM: 23,17s \| Tools: 1,49s) | **1,79x mais rápido** no 120B |

---

## 5. Principais Insights de Engenharia (Lições Aprendidas)

1. **O Paradoxo de Tokens em Loops ReAct (*Parallel Tool Calling*):**
   Modelos menores (`30B-A3B`) respondem mais rápido por chamada individual (~600–800 ms), mas tendem a chamar **uma ferramenta por turno** e fazer *over-fetching* no RAG. Como cada turno reenvia todo o histórico da conversa, dobrar o número de turnos mais que dobra os `prompt_tokens` (`9.215` $\rightarrow$ `21.891`), tornando o modelo maior **mais barato e rápido no acumulado**.
2. **Roteamento Híbrido por Papel (*Model Routing*):**
   * **Nós de turno único com schema rígido** (ex.: `Architect` gerando JSON Pydantic): use modelos leves (`nemotron-3.5-lightning-30b-a3b`) para baixa latência.
   * **Loops agênticos multi-turno com ferramentas**: use modelos de maior capacidade (`nemotron-3.5-super-vl-120b-a12b`) que agrupam chamadas em paralelo e convergem em menos turnos.
3. **Context Engineering > Prompt Gigante:**
   Encher o prompt inicial com dezenas de regras negativas degrada a atenção do modelo no primeiro passe. Manter 5 regras centrais e injetar dicas cirúrgicas **somente quando o compilador acusa aquele erro específico** (*Dynamic Error-Hint Injection*) elevou o Pass@1 de **28,6% para 85,7%**.
4. **Busca Híbrida é Obrigatória para Código:**
   Embeddings puros falham em nomes exatos de métodos (`move_and_slide`, `action_add_event`), enquanto busca lexical pura falha em perguntas conceituais (*"como fazer fade sem bloquear física"*). A fusão via **Reciprocal Rank Fusion (RRF)** resolve ambos sem calibrar pesos manuais.
5. **Isolamento de Estado em Evals A/B:**
   Sempre limpe artefatos gerados anteriormente em `workspace/` antes de comparar modelos; caso contrário, o segundo modelo pode ler o arquivo criado pelo primeiro e mascarar a métrica real.

---

## 6. Como Visualizar e Explorar o Projeto

### Visualizar Grafos e Traces
* **Grafos LangGraph no Terminal/Browser:** Qualquer grafo compilado neste projeto (`swarm`, `agentic_rag`, `telemetry_agent`) pode exportar sua topologia Mermaid diretamente via Python:
  ```bash
  uv run python -c "from step8_trajectory_telemetry import telemetry_agent; print(telemetry_agent.get_graph().draw_mermaid())"
  ```
* **Inspeção de Trajetórias (`evals/traces/`):** Cada execução do `step8` salva um JSON estruturado com `spans` (`llm_call` e `tool_call`), assinaturas de deduplicação e tempos por etapa.

### Executar os Agentes e a Demo Jogável no Godot 4

```bash
# 1. Instalar dependências com uv
uv sync

# 2. Configurar chave de API (ou apontar LLM_BASE_URL para servidor local OpenAI-compatível)
echo 'NVIDIA_API_KEY="sua-chave-aqui"' > .env

# 3. Swarm paralelo + Benchmark multi-modelo
uv run --env-file .env python step3_parallel_swarm.py
uv run --env-file .env python evals/run_benchmark.py

# 4. Agente com Hybrid RAG, validação em runtime e telemetria
uv run --env-file .env python step5_agentic_rag.py
uv run --env-file .env python step6_runtime_scene_swarm.py
uv run --env-file .env python step8_trajectory_telemetry.py

# 5. Gerar e jogar a demo 2D no Godot 4
uv run --env-file .env python step7_playable_demo_agent.py
godot --path workspace res://demo_playable.tscn
```
