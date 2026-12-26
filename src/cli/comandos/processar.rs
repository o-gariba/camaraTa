//! Subcomando `camaraTa processar`:
//! executa o pipeline offline completo (DSP -> Silero VAD -> Whisper Vulkan -> Diarização ONNX
//! -> Pós-processamento temporal -> Assinaturas de voz -> Markdown + JSON) e, opcionalmente,
//! inicia a revisão interativa guiada.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::adaptadores::asr::whisper_cpp::MotorWhisperCpp;
use crate::adaptadores::audio::dsp::{
    aplicar_gate_vazamento_cruzado, aplicar_passa_banda_voz, carregar_audio_dual_track,
    TAXA_AMOSTRAGEM_HZ,
};
use crate::adaptadores::diarization::onnx::DiarizadorOnnx;
use crate::adaptadores::saida::{renderizar_markdown, salvar_markdown, salvar_sessao_json};
use crate::adaptadores::vad::silero::{OpcoesVad, SileroVad};
use crate::cli::comandos::revisar::{self, OpcoesRevisaoCli};
use crate::infra::config::{CaminhosApp, ConfiguracaoApp};
use crate::infra::modelos::CaminhosModelos;
use crate::nucleo::dominio::{EstagioPipeline, Participante, SegmentoFala, Sessao, TrilhasAudio};
use crate::nucleo::pos_processamento::{
    atribuir_e_suavizar_locutores, OpcoesSuavizacao, RegistroAssinaturasVoz, LOCUTOR_OPERADOR,
};
use crate::nucleo::revisao::VocabularioAprendido;

pub struct OpcoesProcessar {
    pub audio_primario: PathBuf,
    pub audio_mic: Option<PathBuf>,
    pub saida_md: Option<PathBuf>,
    pub limiar_assinatura: f32,
    pub limiar_cluster: f32,
    pub revisar_ao_final: bool,
}

pub fn executar(opcoes: OpcoesProcessar) -> ExitCode {
    match executar_interno(opcoes) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("Erro no processamento: {msg}");
            ExitCode::from(1)
        }
    }
}

fn executar_interno(opcoes: OpcoesProcessar) -> Result<(), String> {
    let inicio_total = Instant::now();
    if !opcoes.audio_primario.exists() {
        return Err(format!(
            "arquivo de audio nao encontrado: {}",
            opcoes.audio_primario.display()
        ));
    }

    let caminhos = CaminhosApp::descobrir().map_err(|e| e.to_string())?;
    caminhos
        .garantir_diretorios_seguros()
        .map_err(|e| e.to_string())?;
    let cfg = ConfiguracaoApp::carregar(&caminhos.arquivo_config).map_err(|e| e.to_string())?;
    let modelos = CaminhosModelos::localizar_no_cache(&caminhos.diretorio_modelos)
        .map_err(|e| e.to_string())?;

    let arq_vocab = caminhos.diretorio_dados.join("vocabulario_aprendido.json");
    let arq_assinaturas = caminhos.diretorio_dados.join("assinaturas_voz.json");
    let vocabulario = VocabularioAprendido::carregar(&arq_vocab).unwrap_or_default();
    let registro_voz = RegistroAssinaturasVoz::carregar(&arq_assinaturas).unwrap_or_default();

    let (md_path, json_path, titulo) = resolver_caminhos_saida(&opcoes);

    // 1. Carregamento e pré-processamento DSP puro
    eprintln!(
        "[1/5] Carregando audio e aplicando DSP (passa-banda 80Hz-7.5kHz + cross-channel gate)..."
    );
    let audio = carregar_audio_dual_track(&opcoes.audio_primario, opcoes.audio_mic.as_deref())
        .map_err(|e| e.to_string())?;
    let duracao_seg = audio.sistema.len() as f64 / f64::from(TAXA_AMOSTRAGEM_HZ);
    let sis_filtrado = aplicar_passa_banda_voz(&audio.sistema, TAXA_AMOSTRAGEM_HZ);
    let mic_filtrado = audio.microfone.as_ref().map(|mic| {
        let sem_vazamento = aplicar_gate_vazamento_cruzado(&audio.sistema, mic);
        aplicar_passa_banda_voz(&sem_vazamento, TAXA_AMOSTRAGEM_HZ)
    });

    // 2. Silero VAD v5 nos dois canais
    eprintln!("[2/5] Executando Silero VAD v5 (eliminando silencios e alucinacoes)...");
    let mut vad = SileroVad::carregar(&modelos.silero_vad).map_err(|e| e.to_string())?;
    let intervalos_sis = vad
        .detectar_fala(&sis_filtrado, OpcoesVad::default())
        .map_err(|e| e.to_string())?;
    let intervalos_mic = match &mic_filtrado {
        Some(mic) => vad
            .detectar_fala(mic, OpcoesVad::default())
            .map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let fala_sis_seg: f64 = intervalos_sis
        .iter()
        .map(|i| i.fim_seg - i.inicio_seg)
        .sum();
    let fala_mic_seg: f64 = intervalos_mic
        .iter()
        .map(|i| i.fim_seg - i.inicio_seg)
        .sum();
    eprintln!(
        "      Duracao total: {:.1}s | Fala detectada -> sistema: {:.1}s ({} blocos), mic: {:.1}s ({} blocos)",
        duracao_seg,
        fala_sis_seg,
        intervalos_sis.len(),
        fala_mic_seg,
        intervalos_mic.len()
    );

    // 3. Transcrição Whisper Large v3 Turbo (Vulkan/CPU)
    eprintln!(
        "[3/5] Transcrevendo com whisper.cpp (large-v3-turbo-q5_0 / {})...",
        if cfg!(feature = "vulkan") {
            "Vulkan GPU"
        } else {
            "CPU"
        }
    );
    let prompt_inicial = vocabulario.montar_prompt_inicial();
    let motor_asr = MotorWhisperCpp::carregar(&modelos.whisper).map_err(|e| e.to_string())?;
    let mut segs_sis = motor_asr
        .transcrever_intervalos(
            &sis_filtrado,
            &intervalos_sis,
            &cfg.idioma_padrao,
            "",
            prompt_inicial.as_deref(),
        )
        .map_err(|e| e.to_string())?;
    let segs_mic = match &mic_filtrado {
        Some(mic) => motor_asr
            .transcrever_intervalos(
                mic,
                &intervalos_mic,
                &cfg.idioma_padrao,
                LOCUTOR_OPERADOR,
                prompt_inicial.as_deref(),
            )
            .map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    drop(motor_asr);

    // 4. Diarização adaptativa ONNX (apenas trilha do sistema)
    eprintln!("[4/5] Diarizando locutores no canal do sistema (ONNX offline, sem HF_TOKEN)...");
    let mut diarizador = DiarizadorOnnx::carregar(&modelos.pyannote_seg, &modelos.wespeaker)
        .map_err(|e| e.to_string())?;
    let res_diar = diarizador
        .diarizar(&sis_filtrado, opcoes.limiar_cluster)
        .map_err(|e| e.to_string())?;

    // 5. Pós-processamento temporal (nearest-neighbor ±500 ms + histerese <1,2 s) + assinaturas
    eprintln!("[5/5] Aplicando pos-processamento temporal, assinaturas de voz e exportacao...");
    atribuir_e_suavizar_locutores(&mut segs_sis, &res_diar.turnos, OpcoesSuavizacao::default());

    let mut segs_finais: Vec<SegmentoFala> = Vec::with_capacity(segs_sis.len() + segs_mic.len());
    segs_finais.extend(segs_sis);
    segs_finais.extend(segs_mic);
    segs_finais.sort_by(|a, b| a.inicio_seg.total_cmp(&b.inicio_seg));

    let mut participantes = construir_participantes(&segs_finais, &res_diar.centroides);
    registro_voz.aplicar_em_participantes(&mut participantes, opcoes.limiar_assinatura);

    let trilhas = match opcoes.audio_mic {
        Some(mic) => TrilhasAudio::Separadas {
            sistema: opcoes.audio_primario.clone(),
            microfone: Some(mic),
        },
        None => TrilhasAudio::EstereoUnico {
            arquivo: opcoes.audio_primario.clone(),
        },
    };
    let id_sessao = sanitizar_id(&titulo);
    let mut sessao =
        Sessao::nova(id_sessao, timestamp_unix_iso(), trilhas).map_err(|e| e.to_string())?;
    sessao.segmentos = segs_finais;
    sessao.participantes = participantes;
    let correcoes_auto = vocabulario.aplicar_correcoes_na_sessao(&mut sessao);

    let _ = sessao.registrar_checkpoint(EstagioPipeline::Transcrita, json_path.clone());
    let _ = sessao.registrar_checkpoint(EstagioPipeline::Diarizada, json_path.clone());
    let _ = sessao.registrar_checkpoint(EstagioPipeline::Identificada, json_path.clone());

    salvar_sessao_json(&sessao, &json_path).map_err(|e| e.to_string())?;
    let md = renderizar_markdown(&sessao, &titulo);
    salvar_markdown(&md, &md_path).map_err(|e| e.to_string())?;

    println!(
        "Concluido em {:.1}s!\n  Markdown : {}\n  Sessao   : {}\n  Locutores: {} detectado(s) | Correcoes automaticas aplicadas: {}",
        inicio_total.elapsed().as_secs_f64(),
        md_path.display(),
        json_path.display(),
        sessao.participantes.len(),
        correcoes_auto
    );

    if opcoes.revisar_ao_final {
        let code = revisar::executar(OpcoesRevisaoCli {
            sessao_json: json_path,
            saida_md: Some(md_path),
            max_perguntas: None,
            todas: false,
        });
        if code != ExitCode::SUCCESS {
            return Err("revisao interativa encerrou com erro".to_string());
        }
    }

    Ok(())
}

fn construir_participantes(
    segmentos: &[SegmentoFala],
    centroides: &BTreeMap<String, Vec<f32>>,
) -> Vec<Participante> {
    let mut tempos: BTreeMap<String, f64> = BTreeMap::new();
    for seg in segmentos {
        let dur = (seg.fim_seg - seg.inicio_seg).max(0.0);
        *tempos.entry(seg.locutor_id.clone()).or_insert(0.0) += dur;
    }

    tempos
        .into_iter()
        .map(|(locutor_id, tempo_fala_seg)| {
            let nome_exibicao = if locutor_id == LOCUTOR_OPERADOR {
                Some(LOCUTOR_OPERADOR.to_string())
            } else {
                None
            };
            let confianca = if locutor_id == LOCUTOR_OPERADOR {
                1.0
            } else {
                0.0
            };
            Participante {
                embedding_centroide: centroides.get(&locutor_id).cloned(),
                locutor_id,
                nome_exibicao,
                confianca,
                tempo_fala_seg,
                evidencias: Vec::new(),
            }
        })
        .collect()
}

fn resolver_caminhos_saida(opcoes: &OpcoesProcessar) -> (PathBuf, PathBuf, String) {
    let md_path = opcoes.saida_md.clone().unwrap_or_else(|| {
        let nome = opcoes
            .audio_primario
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("transcricao");
        let limpo = nome
            .replace("_sistema.wav", ".md")
            .replace("_estereo.wav", ".md");
        if limpo.ends_with(".md") {
            opcoes.audio_primario.with_file_name(limpo)
        } else {
            opcoes.audio_primario.with_extension("md")
        }
    });
    let json_path = md_path.with_extension("json");
    let titulo = md_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("reuniao")
        .to_string();
    (md_path, json_path, titulo)
}

fn sanitizar_id(bruto: &str) -> String {
    let limpo: String = bruto
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if limpo.is_empty() {
        "sessao".to_string()
    } else {
        limpo
    }
}

fn timestamp_unix_iso() -> String {
    let segs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix:{segs}")
}

/// Helper reutilizado por `gravar` para saber o caminho esperado de saída.
pub fn caminho_md_para_wav(wav: &Path) -> PathBuf {
    let nome = wav
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("reuniao.wav")
        .replace("_estereo.wav", ".md")
        .replace("_sistema.wav", ".md");
    if nome.ends_with(".md") {
        wav.with_file_name(nome)
    } else {
        wav.with_extension("md")
    }
}
