import argparse
import gc
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import whisperx
from whisperx.diarize import DiarizationPipeline

MODEL_NAME = "medium"
COMPUTE_TYPE = "int8"
BATCH_SIZE = 4
LANGUAGE = "pt"
MIC_INTERNO = "alsa_input.pci-0000_00_1f.3.analog-stereo"


def format_ts(seconds: float) -> str:
    total = int(seconds or 0)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def free_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gravar_duas_trilhas(usar_mic_padrao: bool) -> tuple[Path, Path]:
    base = f"gravacao_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    sis_path = Path(f"{base}_sistema.wav")
    mic_path = Path(f"{base}_mic.wav")

    cmd_sis = [
        "pw-record",
        "-P", "{ stream.capture.sink=true }",
        "--rate", "16000",
        "--channels", "1",
        "--format", "s16",
        str(sis_path),
    ]
    cmd_mic = ["pw-record"]
    if not usar_mic_padrao:
        cmd_mic += ["--target", MIC_INTERNO]
    cmd_mic += ["--rate", "16000", "--channels", "1", "--format", "s16", str(mic_path)]

    origem_mic = "microfone padrão do sistema" if usar_mic_padrao else f"microfone interno ({MIC_INTERNO})"
    print(f"Gravando sistema ({sis_path}) + {origem_mic} ({mic_path})")
    print("Pressione Ctrl+C uma única vez para encerrar e iniciar a transcrição...")

    proc_sis = subprocess.Popen(cmd_sis)
    proc_mic = subprocess.Popen(cmd_mic)

    try:
        while proc_sis.poll() is None and proc_mic.poll() is None:
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nEncerrando gravação...")
    finally:
        for proc in (proc_sis, proc_mic):
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
        for proc in (proc_sis, proc_mic):
            proc.wait()

    return sis_path, mic_path


def salvar_markdown(segments: list[dict], md_path: Path, titulo: str) -> Path:
    segments_ordenados = sorted(
        segments, key=lambda s: (s.get("start", 0.0), s.get("end", 0.0))
    )

    blocos: list[tuple[float, str, list[str]]] = []
    for seg in segments_ordenados:
        texto = seg.get("text", "").strip()
        if not texto:
            continue
        speaker = seg.get("speaker", "DESCONHECIDO")
        start = seg.get("start", 0.0)
        if blocos and blocos[-1][1] == speaker:
            blocos[-1][2].append(texto)
        else:
            blocos.append((start, speaker, [texto]))

    linhas = [f"# Transcrição — {titulo}\n"]
    for start, speaker, textos in blocos:
        linhas.append(f"**`[{format_ts(start)}]` {speaker}:**")
        linhas.append(" ".join(textos) + "\n")

    md_path.write_text("\n".join(linhas), encoding="utf-8")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="MVP de gravação (sistema + mic) e transcrição diarizada.")
    parser.add_argument("sistema", nargs="?", help="WAV já gravado do sistema (opcional)")
    parser.add_argument("mic", nargs="?", help="WAV já gravado do microfone (opcional)")
    parser.add_argument(
        "--mic-padrao",
        action="store_true",
        help="Usa o microfone padrão do PipeWire (ex.: fone Bluetooth) em vez do microfone interno.",
    )
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        sys.exit("Erro: defina export HF_TOKEN='hf_...' antes de executar.")

    if args.sistema:
        sis_path = Path(args.sistema)
        mic_path = Path(args.mic) if args.mic else None
        md_path = sis_path.with_suffix(".md")
    else:
        sis_path, mic_path = gravar_duas_trilhas(args.mic_padrao)
        md_path = Path(sis_path.name.replace("_sistema.wav", ".md"))

    if not sis_path.exists():
        sys.exit(f"Erro: arquivo do sistema não encontrado: {sis_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    audio_sis = whisperx.load_audio(str(sis_path))
    audio_mic = (
        whisperx.load_audio(str(mic_path))
        if mic_path and mic_path.exists() and mic_path.stat().st_size > 1000
        else None
    )

    # 1. Transcrição das duas trilhas com o modelo carregado uma única vez
    print(f"[1/3] Transcrevendo ({MODEL_NAME} / {COMPUTE_TYPE} / {device})...")
    model = whisperx.load_model(MODEL_NAME, device, compute_type=COMPUTE_TYPE, language=LANGUAGE)
    res_sis = model.transcribe(audio_sis, batch_size=BATCH_SIZE)
    res_mic = model.transcribe(audio_mic, batch_size=BATCH_SIZE) if audio_mic is not None else {"segments": []}
    del model
    free_vram()

    # 2. Alinhamento temporal das duas trilhas
    if res_sis["segments"] or res_mic["segments"]:
        print("[2/3] Alinhando timestamps...")
        align_model, metadata = whisperx.load_align_model(language_code=LANGUAGE, device=device)
        if res_sis["segments"]:
            res_sis = whisperx.align(
                res_sis["segments"], align_model, metadata, audio_sis, device, return_char_alignments=False
            )
        if res_mic["segments"] and audio_mic is not None:
            res_mic = whisperx.align(
                res_mic["segments"], align_model, metadata, audio_mic, device, return_char_alignments=False
            )
        del align_model
        free_vram()

    # 3. Diarização apenas no áudio do sistema; microfone vira VOCÊ diretamente
    segs_finais: list[dict] = []
    if res_sis["segments"]:
        print("[3/3] Identificando locutores no áudio do sistema (1 a 10)...")
        diarize_model = DiarizationPipeline(token=hf_token, device=device)
        diarize_segments = diarize_model(audio_sis, min_speakers=1, max_speakers=10)
        res_sis = whisperx.assign_word_speakers(diarize_segments, res_sis)
        del diarize_model
        free_vram()
        segs_finais.extend(res_sis["segments"])

    for seg in res_mic["segments"]:
        seg["speaker"] = "VOCÊ"
        segs_finais.append(seg)

    salvar_markdown(segs_finais, md_path, md_path.stem)
    print(f"Concluído: {md_path}")


if __name__ == "__main__":
    main()

