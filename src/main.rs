use std::process::ExitCode;

use clap::Parser;
use tracing_subscriber::EnvFilter;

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
    }
}
