//! Interface de linha de comando (CLI) do `camaraTa` em português brasileiro.

pub mod comandos;

use std::path::PathBuf;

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

    /// Baixa e valida (SHA-256) os modelos 100% abertos sem exigir HF_TOKEN.
    #[command(alias = "setup")]
    Configurar {
        /// Forca novo download mesmo se os modelos ja estiverem no cache com SHA-256 valido.
        #[arg(long)]
        forcar: bool,
    },

    /// Processa 1 WAV estereo (L=Sistema, R=Mic) ou 2 WAVs separados 100% offline.
    Processar {
        /// Arquivo WAV principal (estereo L/R ou trilha do sistema).
        audio: PathBuf,

        /// Arquivo WAV separado do microfone (opcional quando o primario ja e estereo).
        microfone: Option<PathBuf>,

        /// Caminho de saida do arquivo Markdown (tambem gera .json correspondente).
        #[arg(short, long)]
        saida: Option<PathBuf>,

        /// Limiar minimo de similaridade de cosseno para casar assinaturas de voz salvas.
        #[arg(long, default_value_t = 0.65)]
        limiar_voz: f32,

        /// Limiar de distancia de cosseno do clustering adaptativo (menor = mais rigoroso).
        #[arg(long, default_value_t = 0.62)]
        limiar_cluster: f32,

        /// Inicia a revisao interativa guiada logo apos gerar a transcricao.
        #[arg(long)]
        revisar: bool,
    },

    /// Sessao interativa de perguntas sobre termos incertos e locutores sem nome.
    Revisar {
        /// Arquivo sessao.json gerado pelo comando 'processar'.
        sessao_json: PathBuf,

        /// Caminho do Markdown a atualizar (padrao: mesmo nome do .json com extensao .md).
        #[arg(short, long)]
        saida: Option<PathBuf>,

        /// Define diretamente quantas perguntas responder (0..=total).
        #[arg(long)]
        max_perguntas: Option<usize>,

        /// Responde todas as perguntas levantadas sem perguntar a quantidade.
        #[arg(long)]
        todas: bool,
    },

    /// Grava duas trilhas PipeWire com pausa/retomada (p/q) em WAV estereo unico e processa.
    Gravar {
        /// Nome ou ID do dispositivo de microfone no PipeWire (padrao: config.toml ou padrao do SO).
        #[arg(short, long)]
        microfone: Option<String>,

        /// Caminho do arquivo WAV estereo de saida.
        #[arg(short, long)]
        saida: Option<PathBuf>,

        /// Encerra apos salvar o WAV estereo sem executar o 'processar' automaticamente.
        #[arg(long)]
        somente_gravar: bool,

        /// Inicia a revisao interativa guiada ao final do processamento.
        #[arg(long)]
        revisar: bool,
    },
}
