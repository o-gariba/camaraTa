//! Motor de revisão interativa guiada (`camaraTa revisar`) e aprendizado incremental local
//! (`vocabulario_aprendido.json`, permissão `0600`).
//!
//! Substitui a necessidade de criar glossários manuais: analisa confiança por palavra/segmento
//! do Whisper e locutores não identificados, ordena todas as dúvidas por impacto e permite ao
//! operador responder de `0` até `total` perguntas (padrão `10` ou `todas`).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::nucleo::dominio::{EvidenciaIdentidade, OrigemEvidencia, Sessao};
use crate::nucleo::pos_processamento::{LOCUTOR_DESCONHECIDO, LOCUTOR_OPERADOR};

/// Quantidade padrão de perguntas na revisão guiada.
pub const PADRAO_PERGUNTAS_REVISAO: usize = 10;

/// Tipo de dúvida levantada automaticamente após o `processar`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "tipo", rename_all = "snake_case")]
pub enum TipoDuvida {
    TermoIncerto {
        termo_original: String,
        ocorrencias: usize,
        confianca_media: f32,
    },
    LocutorAnonimo {
        locutor_id: String,
        tempo_fala_seg: f64,
    },
}

/// Pergunta pronta para exibição ao operador, sempre acompanhada de contexto e timestamp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerguntaRevisao {
    pub tipo: TipoDuvida,
    pub pontuacao_impacto: f32,
    pub instante_seg: f64,
    pub locutor_contexto: String,
    pub trecho_contexto: String,
}

/// Vocabulário aprendido incrementalmente com as respostas do operador (100% local, `0600`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocabularioAprendido {
    /// Termos corretos aprendidos (alimentam automaticamente o `initial_prompt` das próximas reuniões).
    pub termos_conhecidos: Vec<String>,
    /// Mapeamento determinístico de forma incorreta (minúscula) -> forma correta.
    pub correcoes: BTreeMap<String, String>,
}

impl VocabularioAprendido {
    /// Carrega o vocabulário local, ou inicia vazio se ainda não existir.
    pub fn carregar(caminho: &Path) -> Result<Self, std::io::Error> {
        if !caminho.exists() {
            return Ok(Self::default());
        }
        let conteudo = fs::read_to_string(caminho)?;
        serde_json::from_str(&conteudo)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    /// Salva de forma atômica com permissão restrita `0600` no Unix.
    pub fn salvar_atomico(&self, caminho: &Path) -> Result<(), std::io::Error> {
        if let Some(pai) = caminho.parent() {
            fs::create_dir_all(pai)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(pai, fs::Permissions::from_mode(0o700))?;
            }
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let tmp = caminho.with_extension("json.tmp");
        fs::write(&tmp, json)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
        }
        fs::rename(&tmp, caminho)?;
        Ok(())
    }

    /// Registra um novo termo correto e a correção correspondente para uso futuro.
    pub fn registrar_correcao(&mut self, original: &str, corrigido: &str) {
        let orig_limpo = original.trim().to_lowercase();
        let corr_limpo = corrigido.trim();
        if orig_limpo.is_empty() || corr_limpo.is_empty() {
            return;
        }
        self.correcoes.insert(orig_limpo, corr_limpo.to_string());
        self.registrar_termo_conhecido(corr_limpo);
    }

    /// Adiciona um termo/nome conhecido (evitando duplicatas case-insensitive).
    pub fn registrar_termo_conhecido(&mut self, termo: &str) {
        let limpo = termo.trim();
        if limpo.is_empty() {
            return;
        }
        if !self
            .termos_conhecidos
            .iter()
            .any(|t| t.eq_ignore_ascii_case(limpo))
        {
            self.termos_conhecidos.push(limpo.to_string());
        }
    }

    /// Monta um `initial_prompt` natural e seguro para o Whisper limitado a ~150 tokens (~600 chars).
    pub fn montar_prompt_inicial(&self) -> Option<String> {
        if self.termos_conhecidos.is_empty() {
            return None;
        }
        const MAX_CHARS: usize = 580;
        let mut prompt = String::from("Transcrição em português brasileiro. Termos e nomes: ");
        let mut adicionados = 0usize;
        for termo in &self.termos_conhecidos {
            let separador = if adicionados == 0 { "" } else { ", " };
            if prompt.len() + separador.len() + termo.len() + 1 > MAX_CHARS {
                break;
            }
            prompt.push_str(separador);
            prompt.push_str(termo);
            adicionados += 1;
        }
        if adicionados == 0 {
            None
        } else {
            prompt.push('.');
            Some(prompt)
        }
    }

    /// Aplica correções já aprendidas em todos os segmentos da sessão (case-insensitive, fronteira de palavra).
    pub fn aplicar_correcoes_na_sessao(&self, sessao: &mut Sessao) -> usize {
        let mut total = 0usize;
        for (errado, certo) in &self.correcoes {
            total += substituir_termo_na_sessao(sessao, errado, certo);
        }
        total
    }
}

/// Levanta todas as dúvidas relevantes de uma sessão (locutores anônimos + termos de baixa confiança)
/// ordenadas do maior impacto para o menor.
pub fn levantar_duvidas(
    sessao: &Sessao,
    vocabulario: &VocabularioAprendido,
) -> Vec<PerguntaRevisao> {
    let mut perguntas = Vec::new();
    let conhecidos_lower: HashSet<String> = vocabulario
        .termos_conhecidos
        .iter()
        .map(|t| t.to_lowercase())
        .collect();

    // 1. Locutores ainda anônimos (ordenados por maior tempo de fala)
    for part in &sessao.participantes {
        if part.locutor_id == LOCUTOR_OPERADOR
            || part.locutor_id == LOCUTOR_DESCONHECIDO
            || part.nome_exibicao.is_some()
        {
            continue;
        }
        if let Some(melhor_seg) = sessao
            .segmentos
            .iter()
            .filter(|s| s.locutor_id == part.locutor_id && s.texto.split_whitespace().count() >= 3)
            .max_by(|a, b| a.texto.len().cmp(&b.texto.len()))
            .or_else(|| {
                sessao
                    .segmentos
                    .iter()
                    .find(|s| s.locutor_id == part.locutor_id)
            })
        {
            perguntas.push(PerguntaRevisao {
                tipo: TipoDuvida::LocutorAnonimo {
                    locutor_id: part.locutor_id.clone(),
                    tempo_fala_seg: part.tempo_fala_seg,
                },
                pontuacao_impacto: 5.0 + (part.tempo_fala_seg as f32 / 60.0),
                instante_seg: melhor_seg.inicio_seg,
                locutor_contexto: part.locutor_id.clone(),
                trecho_contexto: truncar_contexto(&melhor_seg.texto, 160),
            });
        }
    }

    // 2. Palavras/termos com baixa confiança do Whisper
    #[derive(Default)]
    struct EstatisticaTermo {
        forma_exibicao: String,
        ocorrencias: usize,
        soma_confianca: f32,
        exemplo_instante: f64,
        exemplo_locutor: String,
        exemplo_trecho: String,
    }

    let mut estatisticas: BTreeMap<String, EstatisticaTermo> = BTreeMap::new();

    for seg in &sessao.segmentos {
        let conf_seg = seg.confianca.unwrap_or(0.85);
        for pal in &seg.palavras {
            let limpa = limpar_pontuacao(&pal.texto);
            if limpa.chars().count() < 3 || eh_palavra_comum_ptbr(&limpa) {
                continue;
            }
            let chave = limpa.to_lowercase();
            if conhecidos_lower.contains(&chave) || vocabulario.correcoes.contains_key(&chave) {
                continue;
            }
            // Considera candidato se confiança da palavra < 0.72 ou segmento < 0.65
            if pal.confianca >= 0.72 && conf_seg >= 0.65 {
                continue;
            }

            let entry = estatisticas
                .entry(chave)
                .or_insert_with(|| EstatisticaTermo {
                    forma_exibicao: limpa.clone(),
                    ocorrencias: 0,
                    soma_confianca: 0.0,
                    exemplo_instante: seg.inicio_seg,
                    exemplo_locutor: seg.locutor_id.clone(),
                    exemplo_trecho: truncar_contexto(&seg.texto, 160),
                });
            entry.ocorrencias += 1;
            entry.soma_confianca += pal.confianca;
        }
    }

    for est in estatisticas.into_values() {
        let conf_media = est.soma_confianca / est.ocorrencias as f32;
        let impacto = (1.0 - conf_media).max(0.05) * (1.0 + (est.ocorrencias as f32).ln());
        perguntas.push(PerguntaRevisao {
            tipo: TipoDuvida::TermoIncerto {
                termo_original: est.forma_exibicao,
                ocorrencias: est.ocorrencias,
                confianca_media: conf_media,
            },
            pontuacao_impacto: impacto,
            instante_seg: est.exemplo_instante,
            locutor_contexto: est.exemplo_locutor,
            trecho_contexto: est.exemplo_trecho,
        });
    }

    perguntas.sort_by(|a, b| b.pontuacao_impacto.total_cmp(&a.pontuacao_impacto));
    perguntas
}

/// Interpreta a escolha do operador sobre quantas perguntas responder (`0..=total`, padrão 10, `'t'` = todas).
pub fn interpretar_quantidade_perguntas(entrada: &str, total: usize) -> Option<usize> {
    if total == 0 {
        return Some(0);
    }
    let limpo = entrada.trim().to_ascii_lowercase();
    if limpo.is_empty() {
        return Some(total.min(PADRAO_PERGUNTAS_REVISAO));
    }
    if matches!(limpo.as_str(), "t" | "todas" | "all") {
        return Some(total);
    }
    let n = limpo.parse::<usize>().ok()?;
    if n <= total {
        Some(n)
    } else {
        None
    }
}

/// Substitui todas as ocorrências de um termo (case-insensitive com fronteira de palavra) na sessão.
pub fn substituir_termo_na_sessao(sessao: &mut Sessao, original: &str, novo: &str) -> usize {
    let escaped = regex::escape(original.trim());
    if escaped.is_empty() {
        return 0;
    }
    let Ok(re) = Regex::new(&format!(r"(?i)\b{escaped}\b")) else {
        return 0;
    };

    let mut substituicoes = 0usize;
    for seg in &mut sessao.segmentos {
        let count = re.find_iter(&seg.texto).count();
        if count > 0 {
            seg.texto = re.replace_all(&seg.texto, novo).into_owned();
            substituicoes += count;
        }
        for pal in &mut seg.palavras {
            if re.is_match(&pal.texto) {
                pal.texto = re.replace_all(&pal.texto, novo).into_owned();
                pal.confianca = 1.0;
            }
        }
    }
    substituicoes
}

/// Aplica um nome confirmado pelo operador a um locutor da sessão.
pub fn renomear_participante_na_sessao(sessao: &mut Sessao, locutor_id: &str, nome: &str) {
    let nome_limpo = nome.trim();
    if nome_limpo.is_empty() {
        return;
    }
    for part in &mut sessao.participantes {
        if part.locutor_id == locutor_id {
            part.nome_exibicao = Some(nome_limpo.to_string());
            part.confianca = 1.0;
            part.evidencias.push(EvidenciaIdentidade {
                locutor_id: locutor_id.to_string(),
                nome_candidato: nome_limpo.to_string(),
                origem: OrigemEvidencia::Manual,
                confianca: 1.0,
                instante_seg: 0.0,
                trecho: "Confirmado pelo operador em 'camaraTa revisar'".to_string(),
            });
        }
    }
}

fn limpar_pontuacao(palavra: &str) -> String {
    palavra
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .to_string()
}

fn truncar_contexto(texto: &str, max_chars: usize) -> String {
    let limpo = texto.trim();
    if limpo.chars().count() <= max_chars {
        limpo.to_string()
    } else {
        let corte: String = limpo.chars().take(max_chars.saturating_sub(3)).collect();
        format!("{corte}...")
    }
}

fn eh_palavra_comum_ptbr(palavra: &str) -> bool {
    const STOPWORDS: &[&str] = &[
        "que", "para", "com", "uma", "por", "mais", "como", "mas", "foi", "tem", "seu", "sua",
        "dos", "das", "nos", "nas", "isso", "esse", "essa", "aqui", "ali", "entao", "então",
        "tambem", "também", "muito", "pode", "vai", "vão", "nao", "não", "sim", "tudo", "bem",
        "bom", "boa", "noite", "dia", "tarde", "gente", "voce", "você", "voces", "vocês", "ele",
        "ela", "eles", "elas", "nosso", "nossa", "sobre", "fazer", "feito", "esta", "está",
        "estao", "estão", "estava", "tinha", "agora", "depois", "antes", "ainda", "porque",
        "quando", "onde", "qual", "quem", "pelo", "pela", "pelos", "pelas", "acho", "assim",
        "mesmo", "coisa", "coisas", "tempo", "forma", "parte", "todo", "toda", "todos", "todas",
    ];
    let lower = palavra.to_lowercase();
    STOPWORDS.contains(&lower.as_str())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use tempfile::tempdir;

    use super::*;
    use crate::nucleo::dominio::{PalavraTranscrita, Participante, SegmentoFala, TrilhasAudio};

    fn sessao_teste() -> Sessao {
        let mut s = Sessao::nova(
            "reuniao_teste",
            "2026-12-25T23:00:00Z",
            TrilhasAudio::EstereoUnico {
                arquivo: PathBuf::from("reuniao.wav"),
            },
        )
        .expect("sessao");
        s.participantes.push(Participante {
            locutor_id: "LOCUTOR_01".to_string(),
            nome_exibicao: None,
            confianca: 0.0,
            tempo_fala_seg: 95.0,
            embedding_centroide: None,
            evidencias: vec![],
        });
        s.segmentos.push(SegmentoFala {
            inicio_seg: 10.0,
            fim_seg: 15.0,
            locutor_id: "LOCUTOR_01".to_string(),
            texto: "Precisamos falar sobre grofinho e bielodoski.".to_string(),
            confianca: Some(0.55),
            palavras: vec![
                PalavraTranscrita {
                    texto: "grofinho".to_string(),
                    confianca: 0.35,
                },
                PalavraTranscrita {
                    texto: "bielodoski".to_string(),
                    confianca: 0.42,
                },
            ],
        });
        s
    }

    #[test]
    fn interpreta_escolha_flexivel_entre_zero_padrao_e_todas() {
        assert_eq!(interpretar_quantidade_perguntas("", 23), Some(10));
        assert_eq!(interpretar_quantidade_perguntas("", 4), Some(4));
        assert_eq!(interpretar_quantidade_perguntas("t", 23), Some(23));
        assert_eq!(interpretar_quantidade_perguntas("todas", 23), Some(23));
        assert_eq!(interpretar_quantidade_perguntas("0", 23), Some(0));
        assert_eq!(interpretar_quantidade_perguntas("17", 23), Some(17));
        assert_eq!(interpretar_quantidade_perguntas("24", 23), None);
        assert_eq!(interpretar_quantidade_perguntas("abc", 23), None);
    }

    #[test]
    fn levanta_duvidas_aplica_correcoes_e_persiste_vocabulario() {
        let dir = tempdir().expect("tempdir");
        let arq = dir.path().join("vocabulario_aprendido.json");
        let mut vocab = VocabularioAprendido::default();
        let mut sessao = sessao_teste();

        let duvidas = levantar_duvidas(&sessao, &vocab);
        assert_eq!(duvidas.len(), 3); // 1 locutor + 2 termos

        let qtd = substituir_termo_na_sessao(&mut sessao, "grofinho", "Agrofin");
        assert_eq!(qtd, 1);
        assert!(sessao.segmentos[0].texto.contains("Agrofin"));

        vocab.registrar_correcao("grofinho", "Agrofin");
        vocab.salvar_atomico(&arq).expect("salvar vocabulario");

        let recarregado = VocabularioAprendido::carregar(&arq).expect("recarregar");
        let prompt = recarregado
            .montar_prompt_inicial()
            .expect("deve gerar initial_prompt");
        assert!(prompt.contains("Agrofin"));
        assert!(prompt.len() <= 600);
    }
}
