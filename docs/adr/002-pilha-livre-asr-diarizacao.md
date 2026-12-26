# ADR-002: Pilha 100% Livre e Offline para ASR, Diarização e Síntese

- **Status**: Aprovado
- **Data**: 2026-12-25

## Contexto

O `camaraTa` deve ser Software Livre, funcionar 100% offline por padrão, rodar nos recursos disponíveis em notebooks comuns e dispensar tokens pagos de LLM ou cadastros obrigatórios em plataformas externas.

## Decisão

Adotar uma pilha modular baseada exclusivamente em componentes livres e modelos de pesos abertos por padrão:

1. **Transcrição (ASR)**: `whisper.cpp` (MIT) com modelos GGML quantizados (`Q5_0`/`Q8_0`), com suporte progressivo a CPU (AVX2/NEON), GPU integrada/dedicada via **Vulkan** e GPU NVIDIA via **CUDA**.
2. **Diarização de Locutores**: `sherpa-onnx` (Apache-2.0) executando modelos ONNX abertos (`pyannote-segmentation` + `wespeaker`/`3dspeaker`), eliminando PyTorch e `HF_TOKEN`.
3. **Identificação de Nomes (Zero-LLM)**: motor multi-sinal em PT-BR combinando autoapresentação na fala inicial, vocativos por adjacência de turno, léxico público de prenomes (IBGE) e assinatura de voz local opcional.
4. **Síntese em 3 Camadas**:
   - **Nível 1 (Padrão, 0 tokens)**: síntese extrativa determinística em CPU (TextTiling + YAKE! PT-BR + LexRank/MMR + extratores de decisões/ações/perguntas + métricas de fala).
   - **Nível 2 (Opcional local, 0 tokens)**: embeddings ONNX INT8 ou SLM local quantizado via `llama.cpp`/`Ollama`.
   - **Nível 3 (Estritamente opt-in)**: `PortaProvedorLlm` com implementações iniciais `AdaptadorOpenAiCompativel` (servidores livres na rede local), `AdaptadorDeepSeek` e `AdaptadorGemini`, sempre precedidos por `FiltroPii`.

## Consequências

- Zero dependência de internet após o `configurar`.
- Redução drástica no uso de RAM/VRAM em relação ao MVP Python/PyTorch.
- Possibilidade de ativar aceleração via Vulkan até em notebooks com GPU integrada Intel/AMD.
