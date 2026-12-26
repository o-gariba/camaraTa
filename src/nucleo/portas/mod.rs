//! Portas (interfaces/traits) da Arquitetura Hexagonal do `camaraTa`.
//!
//! Cada capacidade externa (áudio, ASR, diarização, identificação, síntese,
//! provedor LLM opt-in e cofre de segredos) é definida aqui como contrato
//! estável para permitir adaptadores intercambiáveis Linux/Windows e testes puros.

use std::path::Path;

use thiserror::Error;

use crate::nucleo::dominio::{EvidenciaIdentidade, Participante, SegmentoFala, Sintese};

/// Erro genérico retornado pelos adaptadores das portas.
#[derive(Debug, Error)]
pub enum ErroPorta {
    #[error("recurso indisponivel no sistema: {0}")]
    Indisponivel(String),
    #[error("operacao de rede bloqueada em modo offline-first: {0}")]
    RedeBloqueada(String),
    #[error("falha de execucao no adaptador: {0}")]
    Execucao(String),
}

/// Dispositivo de áudio enumerado pelo backend do sistema operacional.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DispositivoAudio {
    pub id: String,
    pub nome: String,
    pub direcao: DirecaoAudio,
    pub padrao: bool,
}

/// Direção do fluxo de áudio (entrada = microfone, saída = sink/loopback do sistema).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DirecaoAudio {
    Entrada,
    Saida,
}

/// Contrato para captura dual-track (PipeWire/PulseAudio no Linux; WASAPI no Windows).
pub trait PortaCapturaAudio {
    fn listar_dispositivos(&self) -> Result<Vec<DispositivoAudio>, ErroPorta>;
    fn gravar_duas_trilhas(
        &self,
        destino_sistema: &Path,
        destino_microfone: &Path,
        dispositivo_mic: Option<&str>,
    ) -> Result<(), ErroPorta>;
}

/// Contrato para motores de transcrição local (ex.: `whisper.cpp`, ONNX).
pub trait PortaTranscricao {
    fn transcrever(&self, caminho_wav: &Path, idioma: &str)
        -> Result<Vec<SegmentoFala>, ErroPorta>;
}

/// Contrato para motores de diarização local (ex.: `sherpa-onnx` sem `HF_TOKEN`).
pub trait PortaDiarizacao {
    fn diarizar(
        &self,
        caminho_wav: &Path,
        segmentos: &[SegmentoFala],
        min_locutores: usize,
        max_locutores: usize,
    ) -> Result<Vec<SegmentoFala>, ErroPorta>;
}

/// Contrato para resolução automática de nomes de participantes (Zero-LLM).
pub trait PortaIdentificacao {
    fn identificar_participantes(
        &self,
        segmentos: &[SegmentoFala],
    ) -> Result<(Vec<Participante>, Vec<EvidenciaIdentidade>), ErroPorta>;
}

/// Contrato para geração de síntese (Nível 1 extrativo, Nível 2 SLM local ou Nível 3 opt-in).
pub trait PortaSintese {
    fn sintetizar(
        &self,
        segmentos: &[SegmentoFala],
        participantes: &[Participante],
    ) -> Result<Sintese, ErroPorta>;
}

/// Provedor externo suportado no Nível 3 (estritamente opt-in com `FiltroPii`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TipoProvedorLlm {
    OpenAiCompativel,
    DeepSeek,
    Gemini,
}

/// Contrato para adaptadores de LLM (servidores livres na rede local, DeepSeek ou Gemini).
pub trait PortaProvedorLlm {
    fn tipo(&self) -> TipoProvedorLlm;
    fn completar(&self, prompt_sistema: &str, texto_sanitizado: &str) -> Result<String, ErroPorta>;
}

/// Contrato para armazenamento seguro de credenciais (Keyring do SO / variáveis de ambiente).
pub trait PortaSegredos {
    fn obter_segredo(&self, chave: &str) -> Result<Option<String>, ErroPorta>;
    fn salvar_segredo(&self, chave: &str, valor: &str) -> Result<(), ErroPorta>;
    fn remover_segredo(&self, chave: &str) -> Result<(), ErroPorta>;
}
