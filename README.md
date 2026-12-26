# camaraTa

Ferramenta CLI **100% Software Livre (GNU GPLv3)**, **offline-first** e de **alta eficiência computacional** em Rust para gravação dual-track de reuniões, transcrição diarizada local, identificação persistente de participantes e revisão guiada com aprendizado incremental.

## Princípios do Projeto

- **Offline-first e privacidade por padrão**: após `camaraTa configurar`, zero tráfego de rede durante gravação, transcrição, diarização ou revisão.
- **Eficiência máxima em hardware comum**: `whisper.cpp` (`ggml-large-v3-turbo-q5_0` com seleção automática de GPU Vulkan dedicada ou CPU SIMD) + `ONNX Runtime` (`Silero VAD v5` + `pyannote-segmentation-3.0` + `WeSpeaker ResNet34`), **sem PyTorch, sem `wav2vec2` e sem `HF_TOKEN`**.
- **Software Livre**: licenciado sob **GNU GPLv3** ([LICENSE](LICENSE)).

## Uso Rápido (Linux)

```bash
# 1. Avaliar hardware, áudio PipeWire e perfil recomendado
./target/debug/camaraTa diagnostico

# 2. Baixar e validar (SHA-256) os 4 modelos livres (uma única vez)
./target/debug/camaraTa configurar

# 3. Gravar reunião com pausa/retomada ([p] pausar/retomar | [q] encerrar e processar)
./target/debug/camaraTa gravar --revisar

# 4. Ou processar WAV estéreo (L=Sistema, R=Mic) ou 2 WAVs separados já existentes
./target/debug/camaraTa processar sistema.wav mic.wav --revisar

# 5. Revisar termos incertos e locutores sem nome em qualquer sessão já processada
./target/debug/camaraTa revisar reuniao.json
```

> Para gerar o binário otimizado de produção: `cargo build --release` (gera `target/release/camaraTa`).

## Recursos Implementados (V0 + V1a + V1b + V2-Essencial)

- **`diagnostico` (`doctor`)**: detecta CPU/SIMD, RAM, disco, GPU NVIDIA/Vulkan e dispositivos PipeWire (`wpctl`) com saída humana e `--json`.
- **`configurar` (`setup`)**: baixa e verifica SHA-256 dos 4 modelos abertos (~608 MiB total) com permissões XDG `0700`/`0600`.
- **Pré-processamento DSP em Rust puro**: filtro passa-banda 80 Hz–7,5 kHz, Cross-Channel Energy Gate (suprimindo vazamento sistema → mic) e normalização RMS ativa pós-VAD.
- **Silero VAD v5 + `whisper.cpp` (Vulkan/CPU)**: elimina alucinações em silêncio e extrai timestamps + confiança por palavra.
- **Diarização ONNX adaptativa + Pós-processamento**: descobre automaticamente os locutores sem lista prévia, aplica nearest-neighbor (`±500 ms`) + histerese (`< 1,2 s`) e faz matching oportunista contra `assinaturas_voz.json` (`cosine >= 0.65`).
- **`revisar` (Sessão Guiada com Aprendizado Incremental)**: exibe o total de dúvidas encontradas (termos de baixa confiança + locutores sem nome), permite escolher qualquer número de `0` até `todas` (padrão `10`), atualiza `.md`/`.json` sem reprocessar o áudio e salva o aprendizado em `vocabulario_aprendido.json` e `assinaturas_voz.json` (`0600`).
- **`gravar`**: captura dual-track PipeWire sem dispositivo hardcoded, pausa/retomada (`p`/`q`) sem fragmentar a reunião e consolidação em 1 único WAV estéreo sincronizado (16 kHz, L=Sistema, R=Mic).

## Desenvolvimento e Governança Local

Ative os Git hooks do repositório antes do primeiro commit:

```bash
git config core.hooksPath .githooks
```
