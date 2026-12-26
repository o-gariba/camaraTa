# ADR-001: Escolha da Linguagem Rust para o `camaraTa`

- **Status**: Aprovado
- **Data**: 2026-12-25

## Contexto

O MVP original (`legacy/mvp.py`) validou a gravação dual-track e transcrição diarizada em Python com PyTorch, WhisperX e `pyannote-audio`. Apesar de funcional, essa pilha apresentou três limitações críticas para distribuição ampla (incluindo pessoas leigas) e eficiência computacional máxima:

1. Dependência de ~5 GB de bibliotecas Python/CUDA e conflitos frequentes de ambiente (`.venv`, drivers).
2. Alto consumo de VRAM/RAM (sensível em GPUs de 4 GiB como GTX 1650 e lento/pesado em notebooks comuns).
3. Dependência de conta e token proprietário (`HF_TOKEN`) para diarização.

## Decisão

Adotar **Rust** como linguagem principal do `camaraTa` (pacote `camarata`, binário CLI `camaraTa`), sob licença **GNU GPLv3**.

## Consequências

### Positivas
- **Eficiência computacional máxima**: código nativo sem garbage collector, baixo consumo de RAM base (<20 MB) e integração FFI direta com engines C/C++ de inferência (`whisper.cpp`, `sherpa-onnx`, `llama.cpp`).
- **Segurança de memória e domínio**: sistema de tipos forte (`Result`/`Option`, *borrow checker*) reduz classes inteiras de bugs em manipulação de buffers de áudio e checkpoints.
- **Distribuição simples para leigos**: gera um binário único autônomo para Linux (e posteriormente Windows), eliminando instalações de runtime.
- **Captura de áudio nativa multiplataforma**: suporte futuro a PipeWire/PulseAudio no Linux e WASAPI Loopback no Windows sob a mesma `PortaCapturaAudio`.

### Trade-offs
- Tempo de compilação maior ao integrar bindings C/C++ (mitigado por cache no CI e política de build release apenas em tags).
- Contribuidores que compilarem do código-fonte a partir da Etapa V1b precisarão de `cmake`/`clang` instalados (usuários finais usam binários pré-compilados).
