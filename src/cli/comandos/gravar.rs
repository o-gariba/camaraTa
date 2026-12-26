//! Subcomando `camaraTa gravar`:
//! grava duas trilhas PipeWire (L=Sistema, R=Mic) com pausa/retomada (`p`/`q`) em 1 único WAV
//! estéreo sincronizado e dispara automaticamente o `processar` ao encerrar.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::adaptadores::audio::linux_pipewire::gravar_com_pausa_interativa;
use crate::cli::comandos::processar::{self, caminho_md_para_wav, OpcoesProcessar};
use crate::infra::config::{CaminhosApp, ConfiguracaoApp};

pub struct OpcoesGravar {
    pub microfone: Option<String>,
    pub saida_wav: Option<PathBuf>,
    pub somente_gravar: bool,
    pub revisar_ao_final: bool,
}

pub fn executar(opcoes: OpcoesGravar) -> ExitCode {
    let cfg = CaminhosApp::descobrir()
        .ok()
        .and_then(|c| ConfiguracaoApp::carregar(&c.arquivo_config).ok())
        .unwrap_or_default();

    let alvo_mic = opcoes.microfone.or(cfg.microfone_padrao);
    let wav_path = opcoes.saida_wav.unwrap_or_else(|| {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        PathBuf::from(format!("gravacao_{ts}_estereo.wav"))
    });

    match gravar_com_pausa_interativa(&wav_path, alvo_mic.as_deref()) {
        Ok(duracao) => {
            println!(
                "Gravacao salva ({:.1}s): {}",
                duracao.as_secs_f64(),
                wav_path.display()
            );
        }
        Err(e) => {
            eprintln!("Erro na gravacao: {e}");
            return ExitCode::from(1);
        }
    }

    if opcoes.somente_gravar {
        return ExitCode::SUCCESS;
    }

    let md_path = caminho_md_para_wav(&wav_path);
    processar::executar(OpcoesProcessar {
        audio_primario: wav_path,
        audio_mic: None,
        saida_md: Some(md_path),
        limiar_assinatura: 0.65,
        limiar_cluster: 0.62,
        revisar_ao_final: opcoes.revisar_ao_final,
    })
}
