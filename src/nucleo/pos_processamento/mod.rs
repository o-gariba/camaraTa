//! Pós-processamento temporal de diarização (nearest-neighbor ±500 ms + histerese <1,2 s)
//! e registro local de assinaturas de voz (`assinaturas_voz.json`) com similaridade de cosseno.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::nucleo::dominio::{EvidenciaIdentidade, OrigemEvidencia, Participante, SegmentoFala};

/// Rótulo canônico para segmentos que não receberam nenhum locutor antes do fallback.
pub const LOCUTOR_DESCONHECIDO: &str = "DESCONHECIDO";
/// Rótulo canônico do canal do microfone local do operador.
pub const LOCUTOR_OPERADOR: &str = "VOCÊ";

/// Intervalo produzido pela diarização antes da associação com o texto transcrito.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnoDiarizado {
    pub inicio_seg: f64,
    pub fim_seg: f64,
    pub locutor_id: String,
}

/// Parâmetros calibráveis de suavização temporal pós-diarização.
#[derive(Debug, Clone, Copy)]
pub struct OpcoesSuavizacao {
    /// Janela máxima (segundos) para busca do vizinho diarizado mais próximo em segmentos sem locutor.
    pub janela_vizinho_seg: f64,
    /// Duração máxima (segundos) de uma micro-troca candidata à absorção por histerese.
    pub duracao_max_micro_troca_seg: f64,
    /// Pausa acústica máxima (segundos) entre vizinhos para considerar fala contínua.
    pub pausa_max_continuidade_seg: f64,
}

impl Default for OpcoesSuavizacao {
    fn default() -> Self {
        Self {
            janela_vizinho_seg: 0.50,
            duracao_max_micro_troca_seg: 1.20,
            pausa_max_continuidade_seg: 0.45,
        }
    }
}

/// Atribui locutores diarizados aos segmentos de fala com fallback nearest-neighbor (±500 ms)
/// e aplica suavização temporal com histerese (< 1,2 s sem pausa relevante).
pub fn atribuir_e_suavizar_locutores(
    segmentos: &mut [SegmentoFala],
    turnos: &[TurnoDiarizado],
    opcoes: OpcoesSuavizacao,
) {
    // 1. Atribuição primária por maior sobreposição temporal, com fallback nearest-neighbor ±500 ms
    for seg in segmentos.iter_mut() {
        if seg.locutor_id == LOCUTOR_OPERADOR {
            continue;
        }
        if let Some(melhor) = encontrar_locutor_por_sobreposicao(seg, turnos) {
            seg.locutor_id = melhor;
        } else if let Some(vizinho) =
            encontrar_locutor_vizinho(seg, turnos, opcoes.janela_vizinho_seg)
        {
            seg.locutor_id = vizinho;
        } else {
            seg.locutor_id = LOCUTOR_DESCONHECIDO.to_string();
        }
    }

    // 2. Fallback entre segmentos transcritos vizinhos caso ainda reste DESCONHECIDO
    let snapshot: Vec<(f64, f64, String)> = segmentos
        .iter()
        .map(|s| (s.inicio_seg, s.fim_seg, s.locutor_id.clone()))
        .collect();
    for (i, seg) in segmentos.iter_mut().enumerate() {
        if seg.locutor_id != LOCUTOR_DESCONHECIDO {
            continue;
        }
        let mut melhor: Option<(f64, &str)> = None;
        for (j, (ini, fim, loc)) in snapshot.iter().enumerate() {
            if i == j || loc == LOCUTOR_DESCONHECIDO || loc == LOCUTOR_OPERADOR {
                continue;
            }
            let dist = distancia_entre_intervalos(seg.inicio_seg, seg.fim_seg, *ini, *fim);
            if dist <= opcoes.janela_vizinho_seg
                && melhor.is_none_or(|(melhor_dist, _)| dist < melhor_dist)
            {
                melhor = Some((dist, loc.as_str()));
            }
        }
        if let Some((_, loc)) = melhor {
            seg.locutor_id = loc.to_string();
        }
    }

    // 3. Histerese temporal: absorve micro-trocas (<1,2 s) cercadas pelo mesmo locutor sem pausa longa
    if segmentos.len() >= 3 {
        let mut novos_locutores: Vec<String> =
            segmentos.iter().map(|s| s.locutor_id.clone()).collect();

        for i in 1..(segmentos.len() - 1) {
            let atual = &segmentos[i];
            if atual.locutor_id == LOCUTOR_OPERADOR {
                continue;
            }
            let duracao = (atual.fim_seg - atual.inicio_seg).max(0.0);
            if duracao >= opcoes.duracao_max_micro_troca_seg {
                continue;
            }

            let anterior = &segmentos[i - 1];
            let proximo = &segmentos[i + 1];
            if anterior.locutor_id == LOCUTOR_OPERADOR
                || proximo.locutor_id == LOCUTOR_OPERADOR
                || anterior.locutor_id == LOCUTOR_DESCONHECIDO
            {
                continue;
            }

            let pausa_antes = (atual.inicio_seg - anterior.fim_seg).max(0.0);
            let pausa_depois = (proximo.inicio_seg - atual.fim_seg).max(0.0);

            if anterior.locutor_id == proximo.locutor_id
                && anterior.locutor_id != atual.locutor_id
                && pausa_antes <= opcoes.pausa_max_continuidade_seg
                && pausa_depois <= opcoes.pausa_max_continuidade_seg
            {
                novos_locutores[i] = anterior.locutor_id.clone();
            }
        }

        for (seg, loc) in segmentos.iter_mut().zip(novos_locutores) {
            seg.locutor_id = loc;
        }
    }
}

fn encontrar_locutor_por_sobreposicao(
    seg: &SegmentoFala,
    turnos: &[TurnoDiarizado],
) -> Option<String> {
    let mut totais: BTreeMap<&str, f64> = BTreeMap::new();
    for turno in turnos {
        let inicio = seg.inicio_seg.max(turno.inicio_seg);
        let fim = seg.fim_seg.min(turno.fim_seg);
        if fim > inicio {
            *totais.entry(turno.locutor_id.as_str()).or_insert(0.0) += fim - inicio;
        }
    }
    totais
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(loc, _)| loc.to_string())
}

fn encontrar_locutor_vizinho(
    seg: &SegmentoFala,
    turnos: &[TurnoDiarizado],
    janela_max_seg: f64,
) -> Option<String> {
    turnos
        .iter()
        .map(|t| {
            (
                distancia_entre_intervalos(seg.inicio_seg, seg.fim_seg, t.inicio_seg, t.fim_seg),
                t.locutor_id.as_str(),
            )
        })
        .filter(|(dist, _)| *dist <= janela_max_seg)
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, loc)| loc.to_string())
}

fn distancia_entre_intervalos(a_ini: f64, a_fim: f64, b_ini: f64, b_fim: f64) -> f64 {
    if a_fim < b_ini {
        b_ini - a_fim
    } else if b_fim < a_ini {
        a_ini - b_fim
    } else {
        0.0
    }
}

/// Similaridade de cosseno entre dois vetores de embedding (`-1.0..=1.0`).
pub fn similaridade_cosseno(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norma_a = 0.0_f64;
    let mut norma_b = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let xf = f64::from(*x);
        let yf = f64::from(*y);
        dot += xf * yf;
        norma_a += xf * xf;
        norma_b += yf * yf;
    }
    let denom = norma_a.sqrt() * norma_b.sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Normaliza um vetor para norma L2 unitária.
pub fn normalizar_l2(vetor: &[f32]) -> Vec<f32> {
    let norma = vetor
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt();
    if norma <= 1e-12 {
        return vec![0.0; vetor.len()];
    }
    vetor
        .iter()
        .map(|v| (f64::from(*v) / norma) as f32)
        .collect()
}

/// Perfil persistido de assinatura de voz (apenas vetor numérico L2-normalizado, nunca áudio bruto).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerfilVozPersistido {
    pub nome: String,
    pub amostras_integradas: u32,
    pub embedding: Vec<f32>,
}

/// Registro local de assinaturas de voz (`assinaturas_voz.json`, permissão `0600`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RegistroAssinaturasVoz {
    pub perfis: Vec<PerfilVozPersistido>,
}

impl RegistroAssinaturasVoz {
    /// Carrega o registro se existir; caso contrário retorna registro vazio.
    pub fn carregar(caminho: &Path) -> Result<Self, std::io::Error> {
        if !caminho.exists() {
            return Ok(Self::default());
        }
        let conteudo = fs::read_to_string(caminho)?;
        serde_json::from_str(&conteudo)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    /// Salva o registro de forma atômica com permissão restrita `0600` no Unix.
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

    /// Busca o perfil mais próximo acima do limiar de similaridade de cosseno (ex.: `0.65`).
    pub fn encontrar_melhor_correspondencia(
        &self,
        embedding: &[f32],
        limiar_cosseno: f32,
    ) -> Option<(&PerfilVozPersistido, f32)> {
        let mut melhor: Option<(&PerfilVozPersistido, f32)> = None;
        for perfil in &self.perfis {
            let score = similaridade_cosseno(embedding, &perfil.embedding);
            if score >= limiar_cosseno && melhor.is_none_or(|(_, s)| score > s) {
                melhor = Some((perfil, score));
            }
        }
        melhor
    }

    /// Cadastra ou atualiza um perfil usando média móvel ponderada + normalização L2.
    pub fn registrar_ou_atualizar(&mut self, nome: &str, novo_embedding: &[f32]) {
        if novo_embedding.is_empty() {
            return;
        }
        let norm = normalizar_l2(novo_embedding);
        if let Some(existente) = self
            .perfis
            .iter_mut()
            .find(|p| p.nome.eq_ignore_ascii_case(nome) && p.embedding.len() == norm.len())
        {
            let peso_antigo = existente.amostras_integradas as f32;
            let combinado: Vec<f32> = existente
                .embedding
                .iter()
                .zip(norm.iter())
                .map(|(a, b)| (a * peso_antigo + b) / (peso_antigo + 1.0))
                .collect();
            existente.embedding = normalizar_l2(&combinado);
            existente.amostras_integradas = existente.amostras_integradas.saturating_add(1);
        } else {
            self.perfis.push(PerfilVozPersistido {
                nome: nome.to_string(),
                amostras_integradas: 1,
                embedding: norm,
            });
        }
    }

    /// Aplica matching oportunista sobre os participantes da sessão, evitando duplicar o mesmo nome em clusters distintos.
    pub fn aplicar_em_participantes(
        &self,
        participantes: &mut [Participante],
        limiar_cosseno: f32,
    ) {
        if self.perfis.is_empty() {
            return;
        }

        // Ordena pares (indice_participante, nome_perfil, score) do maior para o menor score
        let mut candidatos: Vec<(usize, String, f32)> = Vec::new();
        for (idx, p) in participantes.iter().enumerate() {
            if p.locutor_id == LOCUTOR_OPERADOR || p.nome_exibicao.is_some() {
                continue;
            }
            if let Some(emb) = &p.embedding_centroide {
                for perfil in &self.perfis {
                    let score = similaridade_cosseno(emb, &perfil.embedding);
                    if score >= limiar_cosseno {
                        candidatos.push((idx, perfil.nome.clone(), score));
                    }
                }
            }
        }

        candidatos.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut nomes_usados: Vec<String> = Vec::new();
        for (idx, nome, score) in candidatos {
            if participantes[idx].nome_exibicao.is_some()
                || nomes_usados.iter().any(|n| n.eq_ignore_ascii_case(&nome))
            {
                continue;
            }
            participantes[idx].nome_exibicao = Some(nome.clone());
            participantes[idx].confianca = score;
            participantes[idx].evidencias.push(EvidenciaIdentidade {
                locutor_id: participantes[idx].locutor_id.clone(),
                nome_candidato: nome.clone(),
                origem: OrigemEvidencia::AssinaturaVoz,
                confianca: score,
                instante_seg: 0.0,
                trecho: format!(
                    "Correspondencia por assinatura de voz (cosseno {:.2})",
                    score
                ),
            });
            nomes_usados.push(nome);
        }
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    fn seg(ini: f64, fim: f64, loc: &str, texto: &str) -> SegmentoFala {
        SegmentoFala {
            inicio_seg: ini,
            fim_seg: fim,
            locutor_id: loc.to_string(),
            texto: texto.to_string(),
            confianca: Some(0.9),
            palavras: vec![],
        }
    }

    #[test]
    fn resolve_desconhecido_usando_vizinho_dentro_de_500ms() {
        let turnos = vec![TurnoDiarizado {
            inicio_seg: 0.0,
            fim_seg: 5.0,
            locutor_id: "LOCUTOR_01".to_string(),
        }];
        let mut segs = vec![
            seg(0.2, 4.9, "", "Vamos fechar essa pauta."),
            seg(5.3, 5.6, "", "Ta."),
            seg(8.0, 8.5, "", "Longe demais."),
        ];

        atribuir_e_suavizar_locutores(&mut segs, &turnos, OpcoesSuavizacao::default());
        assert_eq!(segs[0].locutor_id, "LOCUTOR_01");
        assert_eq!(segs[1].locutor_id, "LOCUTOR_01");
        assert_eq!(segs[2].locutor_id, LOCUTOR_DESCONHECIDO);
    }

    #[test]
    fn absorve_micro_troca_menor_que_1_2s_sem_pausa_relevante() {
        let turnos = vec![
            TurnoDiarizado {
                inicio_seg: 0.0,
                fim_seg: 4.0,
                locutor_id: "LOCUTOR_01".to_string(),
            },
            TurnoDiarizado {
                inicio_seg: 4.05,
                fim_seg: 4.80,
                locutor_id: "LOCUTOR_05".to_string(),
            },
            TurnoDiarizado {
                inicio_seg: 4.90,
                fim_seg: 9.0,
                locutor_id: "LOCUTOR_01".to_string(),
            },
        ];
        let mut segs = vec![
            seg(0.1, 3.9, "", "Inicio da frase"),
            seg(4.05, 4.80, "", "meio curto"),
            seg(4.95, 8.8, "", "continuacao da mesma fala"),
        ];

        atribuir_e_suavizar_locutores(&mut segs, &turnos, OpcoesSuavizacao::default());
        assert_eq!(segs[0].locutor_id, "LOCUTOR_01");
        assert_eq!(segs[1].locutor_id, "LOCUTOR_01");
        assert_eq!(segs[2].locutor_id, "LOCUTOR_01");
    }

    #[test]
    fn preserva_troca_real_com_duracao_maior_que_1_2s() {
        let turnos = vec![
            TurnoDiarizado {
                inicio_seg: 0.0,
                fim_seg: 4.0,
                locutor_id: "LOCUTOR_01".to_string(),
            },
            TurnoDiarizado {
                inicio_seg: 4.1,
                fim_seg: 6.0,
                locutor_id: "LOCUTOR_02".to_string(),
            },
            TurnoDiarizado {
                inicio_seg: 6.1,
                fim_seg: 9.0,
                locutor_id: "LOCUTOR_01".to_string(),
            },
        ];
        let mut segs = vec![
            seg(0.1, 3.9, "", "Fala A"),
            seg(4.1, 5.9, "", "Intervencao real mais longa"),
            seg(6.1, 8.9, "", "Retomada A"),
        ];

        atribuir_e_suavizar_locutores(&mut segs, &turnos, OpcoesSuavizacao::default());
        assert_eq!(segs[1].locutor_id, "LOCUTOR_02");
    }

    #[test]
    fn casa_e_persiste_assinaturas_de_voz_por_cosseno() {
        let dir = tempdir().expect("tempdir");
        let arq = dir.path().join("assinaturas_voz.json");

        let mut reg = RegistroAssinaturasVoz::default();
        reg.registrar_ou_atualizar("Davi", &[1.0, 0.0, 0.0]);
        reg.registrar_ou_atualizar("Elisa", &[0.0, 1.0, 0.0]);
        reg.salvar_atomico(&arq).expect("salvar registro");

        let carregado = RegistroAssinaturasVoz::carregar(&arq).expect("carregar registro");
        assert!(carregado
            .encontrar_melhor_correspondencia(&[0.95, 0.2, 0.0], 0.65)
            .is_some_and(|(p, _)| p.nome == "Davi"));
        assert!(carregado
            .encontrar_melhor_correspondencia(&[0.0, 0.0, 1.0], 0.65)
            .is_none());
    }
}
