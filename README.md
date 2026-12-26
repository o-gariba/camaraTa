# camaraTa

Ferramenta CLI **100% Software Livre (GNU GPLv3)**, **offline-first** e de **alta eficiência computacional** em Rust para gravação dual-track de reuniões, transcrição diarizada local, identificação automática de participantes sem LLM e síntese estruturada do que foi falado.

## Princípios do Projeto

- **Offline-first e privacidade por padrão**: nenhum dado de áudio ou texto sai da máquina durante gravação, transcrição, diarização, identificação de nomes ou síntese local.
- **Eficiência máxima em hardware comum**: pensado para rodar bem tanto em notebooks sem GPU dedicada quanto em máquinas com aceleração Vulkan/CUDA, sem exigir PyTorch pesado nem tokens proprietários.
- **Software Livre**: licenciado sob **GNU GPLv3** ([LICENSE](LICENSE)), priorizando engines e modelos abertos (`whisper.cpp`, `sherpa-onnx`, `llama.cpp`).
- **Extensibilidade consciente**: integrações externas (como servidores abertos na rede local via OpenAI-compatible, DeepSeek ou Gemini) serão sempre *opt-in* e precedidas por redação de dados sensíveis (`FiltroPii`).

## Uso Atual (Fatia V1a)

### Diagnóstico do ambiente (`diagnostico` / `doctor`)

Antes de configurar modelos ou gravar reuniões, avalie os recursos da máquina:

```bash
cargo run -- diagnostico
```

Para saída estruturada em JSON (útil para automação e scripts):

```bash
cargo run -- diagnostico --json
```

## Desenvolvimento e Governança Local

Ative os Git hooks do repositório para garantir higiene de segurança e evitar desperdício de CI:

```bash
git config core.hooksPath .githooks
```

Os hooks locais validam automaticamente:
- **Bloqueio de arquivos sensíveis** (`.wav`, `.mp3`, modelos `.bin`/`.onnx`, `.env`, chaves) no `pre-commit`;
- **Formatação Rust** (`cargo fmt --check`) no `pre-commit`;
- **Conventional Commits** (`feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`, `ci:`, `build:`, `perf:`) no `commit-msg`;
- **Análise estática e testes unitários** (`cargo clippy -- -D warnings` e `cargo test --lib`) no `pre-push`.

## Estrutura do Projeto

```text
camaraTa/
├── .github/workflows/    # CI econômico (fail-fast em PR, release apenas em tags)
├── .githooks/            # Barreiras locais de segurança e qualidade
├── docs/
│   ├── adr/              # Registros de Decisão Arquitetural
│   └── modelo-ameacas.md # Modelo de ameaças e privacidade
├── legacy/               # MVP original em Python preservado para referência/benchmark
└── src/
    ├── cli/              # Interface CLI em português brasileiro
    ├── infra/            # Configuração 12-Factor, sondas de diagnóstico e segurança
    └── nucleo/           # Domínio puro e Portas (Arquitetura Hexagonal)
```

## Roadmap em Fatias Verticais

- **V0**: Fundação segura, licença GPLv3, hooks locais, documentação e CI econômico.
- **V1a**: Núcleo hexagonal, configuração XDG 12-Factor e comando `camaraTa diagnostico`.
- **V1b**: `camaraTa processar` 100% offline (`whisper.cpp` + `sherpa-onnx`, sem PyTorch e sem `HF_TOKEN`).
- **V2**: `camaraTa configurar` (modelos com verificação SHA-256) + `camaraTa gravar` dual-track PipeWire + checkpoints atômicos.
- **V3**: Identificação automática de nomes (`participantes`) + síntese local Nível 1 (zero tokens).
- **V4**: Síntese Nível 2 (`llama.cpp`/`Ollama`) + Adapters Nível 3 (`DeepSeek`, `Gemini`, `OpenAiCompativel`) com `FiltroPii` e endurecimento de criptografia/áudio efêmero.
- **V5**: Empacotamento para pessoas leigas (Linux `.deb`/AppImage) e portabilidade Windows (`WASAPI`).
