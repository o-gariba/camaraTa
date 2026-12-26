//! Entidades puras de domínio do `camaraTa`.
//!
//! Este módulo não depende de sistema operacional, rede ou bibliotecas de ML.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Erros puros do domínio do pipeline e da sessão.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ErroDominio {
    #[error("transicao invalida de estagio: nao e possivel ir de {atual:?} para {proximo:?}")]
    TransicaoInvalida {
        atual: EstagioPipeline,
        proximo: EstagioPipeline,
    },
    #[error(
        "identificador de sessao invalido (permitidos apenas letras, digitos, '-' e '_'): {0}"
    )]
    IdSessaoInvalido(String),
}

/// Estágios sequenciais da máquina de estados do pipeline com checkpoints atômicos.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EstagioPipeline {
    Gravada,
    Transcrita,
    Diarizada,
    Identificada,
    Sintetizada,
    Exportada,
}

impl EstagioPipeline {
    /// Retorna a ordem numérica canônica do estágio no pipeline.
    pub fn indice(self) -> u8 {
        match self {
            Self::Gravada => 0,
            Self::Transcrita => 1,
            Self::Diarizada => 2,
            Self::Identificada => 3,
            Self::Sintetizada => 4,
            Self::Exportada => 5,
        }
    }

    /// Verifica se a transição de `self` para `proximo` é válida (avanço estrito ou reexecução do mesmo estágio).
    pub fn pode_avancar_para(self, proximo: Self) -> bool {
        proximo.indice() == self.indice() + 1 || proximo == self
    }
}

/// Trilhas de áudio associadas a uma sessão (WAV estéreo L/R ou par de arquivos separados).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tipo", rename_all = "snake_case")]
pub enum TrilhasAudio {
    EstereoUnico {
        arquivo: PathBuf,
    },
    Separadas {
        sistema: PathBuf,
        microfone: Option<PathBuf>,
    },
}

/// Palavra individual com pontuação de confiança proveniente do Whisper.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PalavraTranscrita {
    pub texto: String,
    pub confianca: f32,
}

/// Segmento individual de fala transcrito, alinhado no tempo e atribuído a um locutor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentoFala {
    pub inicio_seg: f64,
    pub fim_seg: f64,
    pub locutor_id: String,
    pub texto: String,
    #[serde(default)]
    pub confianca: Option<f32>,
    #[serde(default)]
    pub palavras: Vec<PalavraTranscrita>,
}

/// Origem da evidência utilizada para associar um nome real a um `LOCUTOR_XX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrigemEvidencia {
    Autoapresentacao,
    VocativoTurno,
    AssinaturaVoz,
    Manual,
}

/// Evidência auditável de identificação de participante (sempre rastreável).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenciaIdentidade {
    pub locutor_id: String,
    pub nome_candidato: String,
    pub origem: OrigemEvidencia,
    pub confianca: f32,
    pub instante_seg: f64,
    pub trecho: String,
}

/// Participante identificado (ou ainda anônimo) em uma reunião.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Participante {
    pub locutor_id: String,
    pub nome_exibicao: Option<String>,
    pub confianca: f32,
    pub tempo_fala_seg: f64,
    #[serde(default)]
    pub embedding_centroide: Option<Vec<f32>>,
    #[serde(default)]
    pub evidencias: Vec<EvidenciaIdentidade>,
}

/// Tópico segmentado da reunião gerado pela síntese local ou externa.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopicoSintese {
    pub titulo: String,
    pub inicio_seg: f64,
    pub fim_seg: f64,
    pub palavras_chave: Vec<String>,
    pub pontos_principais: Vec<String>,
}

/// Síntese estruturada do que foi discutido na sessão.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sintese {
    pub nivel: NivelSintese,
    pub resumo_geral: String,
    pub topicos: Vec<TopicoSintese>,
    pub decisoes: Vec<String>,
    pub encaminhamentos: Vec<String>,
    pub perguntas_abertas: Vec<String>,
}

/// Camada utilizada para produzir a síntese.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NivelSintese {
    ExtrativoLocal,
    SemanticaLocal,
    SlmLocal,
    AdapterExterno,
}

/// Manifesto persistido atomicamente de uma sessão do `camaraTa`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sessao {
    pub id: String,
    pub criada_em_iso8601: String,
    pub estagio_atual: EstagioPipeline,
    pub trilhas: TrilhasAudio,
    #[serde(default)]
    pub segmentos: Vec<SegmentoFala>,
    #[serde(default)]
    pub participantes: Vec<Participante>,
    #[serde(default)]
    pub checkpoints: BTreeMap<EstagioPipeline, PathBuf>,
}

impl Sessao {
    /// Cria uma nova sessão validando o identificador contra path traversal.
    pub fn nova(
        id: impl Into<String>,
        criada_em_iso8601: impl Into<String>,
        trilhas: TrilhasAudio,
    ) -> Result<Self, ErroDominio> {
        let id = id.into();
        if id.is_empty()
            || !id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(ErroDominio::IdSessaoInvalido(id));
        }

        Ok(Self {
            id,
            criada_em_iso8601: criada_em_iso8601.into(),
            estagio_atual: EstagioPipeline::Gravada,
            trilhas,
            segmentos: Vec::new(),
            participantes: Vec::new(),
            checkpoints: BTreeMap::new(),
        })
    }

    /// Registra o avanço de estágio garantindo ordem válida do pipeline.
    pub fn registrar_checkpoint(
        &mut self,
        estagio: EstagioPipeline,
        caminho_artefato: PathBuf,
    ) -> Result<(), ErroDominio> {
        if !self.estagio_atual.pode_avancar_para(estagio) {
            return Err(ErroDominio::TransicaoInvalida {
                atual: self.estagio_atual,
                proximo: estagio,
            });
        }
        self.estagio_atual = estagio;
        self.checkpoints.insert(estagio, caminho_artefato);
        Ok(())
    }
}

/// Perfis de hardware classificados pelo comando `diagnostico`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PerfilHardware {
    CpuLeve,
    CpuEquilibrado,
    GpuVulkan,
    GpuCuda,
}

/// Recomendação prática produzida pelo diagnóstico para guiar o `configurar`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecomendacaoPerfil {
    pub perfil: PerfilHardware,
    pub backend_asr: String,
    pub modelo_whisper_sugerido: String,
    pub diarizacao_sugerida: String,
    pub sintese_padrao: String,
    pub suporta_slm_local: bool,
    pub justificativa: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejeita_id_sessao_com_path_traversal() {
        let trilhas = TrilhasAudio::Separadas {
            sistema: PathBuf::from("sistema.wav"),
            microfone: None,
        };
        assert!(matches!(
            Sessao::nova("../segredo", "2026-12-25T22:00:00Z", trilhas.clone()),
            Err(ErroDominio::IdSessaoInvalido(_))
        ));
        assert!(matches!(
            Sessao::nova("", "2026-12-25T22:00:00Z", trilhas),
            Err(ErroDominio::IdSessaoInvalido(_))
        ));
    }

    #[test]
    fn valida_transicoes_sequenciais_do_pipeline() {
        let trilhas = TrilhasAudio::EstereoUnico {
            arquivo: PathBuf::from("reuniao.wav"),
        };
        let mut sessao = Sessao::nova("reuniao_20261225", "2026-12-25T22:00:00Z", trilhas)
            .expect("id valido deve criar sessao");

        assert!(sessao
            .registrar_checkpoint(EstagioPipeline::Diarizada, PathBuf::from("d.json"))
            .is_err());

        sessao
            .registrar_checkpoint(EstagioPipeline::Transcrita, PathBuf::from("t.json"))
            .expect("Gravada -> Transcrita e valida");
        sessao
            .registrar_checkpoint(EstagioPipeline::Diarizada, PathBuf::from("d.json"))
            .expect("Transcrita -> Diarizada e valida");

        assert_eq!(sessao.estagio_atual, EstagioPipeline::Diarizada);
        assert_eq!(sessao.checkpoints.len(), 2);
    }

    #[test]
    fn serializa_e_desserializa_sessao_em_json() {
        let trilhas = TrilhasAudio::Separadas {
            sistema: PathBuf::from("sistema.wav"),
            microfone: None,
        };
        let sessao =
            Sessao::nova("sessao_01", "2026-12-25T22:00:00Z", trilhas).expect("sessao valida");
        let json = serde_json::to_string(&sessao).expect("serializacao json");
        let restaurada: Sessao = serde_json::from_str(&json).expect("desserializacao json");
        assert_eq!(sessao, restaurada);
    }
}
