use std::process::ExitCode;

use clap::Parser;
use tracing_subscriber::EnvFilter;

use camarata::cli::comandos::gravar::OpcoesGravar;
use camarata::cli::comandos::processar::OpcoesProcessar;
use camarata::cli::comandos::revisar::OpcoesRevisaoCli;
use camarata::cli::{comandos, Cli, Comandos, FormatoLog};

fn inicializar_logs(nivel: &str, formato: FormatoLog) {
    let filtro = EnvFilter::try_new(nivel).unwrap_or_else(|_| EnvFilter::new("warn"));

    match formato {
        FormatoLog::Texto => {
            tracing_subscriber::fmt()
                .with_env_filter(filtro)
                .with_writer(std::io::stderr)
                .without_time()
                .init();
        }
        FormatoLog::Json => {
            tracing_subscriber::fmt()
                .with_env_filter(filtro)
                .with_writer(std::io::stderr)
                .json()
                .init();
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    inicializar_logs(&cli.log_nivel, cli.log_formato);

    match cli.comando {
        Comandos::Diagnostico { json } => comandos::diagnostico::executar(json),
        Comandos::Configurar { forcar } => comandos::configurar::executar(forcar),
        Comandos::Processar {
            audio,
            microfone,
            saida,
            limiar_voz,
            limiar_cluster,
            revisar,
        } => comandos::processar::executar(OpcoesProcessar {
            audio_primario: audio,
            audio_mic: microfone,
            saida_md: saida,
            limiar_assinatura: limiar_voz,
            limiar_cluster,
            revisar_ao_final: revisar,
        }),
        Comandos::Revisar {
            sessao_json,
            saida,
            max_perguntas,
            todas,
        } => comandos::revisar::executar(OpcoesRevisaoCli {
            sessao_json,
            saida_md: saida,
            max_perguntas,
            todas,
        }),
        Comandos::Gravar {
            microfone,
            saida,
            somente_gravar,
            revisar,
        } => comandos::gravar::executar(OpcoesGravar {
            microfone,
            saida_wav: saida,
            somente_gravar,
            revisar_ao_final: revisar,
        }),
    }
}
