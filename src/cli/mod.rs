//! Interface de linha de comando (CLI) do `camaraTa` em português brasileiro.

pub mod comandos;

use clap::{Parser, Subcommand, ValueEnum};

/// Formato dos logs enviados para `stderr` (princípio 12-Factor).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FormatoLog {
    Texto,
    Json,
}

/// CLI offline-first de Software Livre para gravação, transcrição, identificação e síntese local.
#[derive(Debug, Parser)]
#[command(
    name = "camaraTa",
    version,
    about = "Transcricao diarizada, identificacao de participantes e sintese local (100% Software Livre)",
    long_about = None
)]
pub struct Cli {
    /// Formato dos logs de diagnostico emitidos em stderr.
    #[arg(long, global = true, value_enum, default_value_t = FormatoLog::Texto)]
    pub log_formato: FormatoLog,

    /// Nivel de detalhamento dos logs em stderr (error, warn, info, debug).
    #[arg(long, global = true, env = "CAMARATA_LOG", default_value = "warn")]
    pub log_nivel: String,

    #[command(subcommand)]
    pub comando: Comandos,
}

#[derive(Debug, Subcommand)]
pub enum Comandos {
    /// Avalia hardware (CPU/SIMD, RAM, GPU, disco) e audio antes de configurar modelos.
    #[command(alias = "doctor")]
    Diagnostico {
        /// Emite o relatorio completo em JSON estruturado no stdout.
        #[arg(long)]
        json: bool,
    },
}
