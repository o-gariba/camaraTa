//! Diarização adaptativa 100% offline via ONNX Runtime (`ort`) + `knf-rs`:
//! 1. `pyannote-segmentation-3.0.onnx` detecta turnos de fala limpa em janelas de 10 s.
//! 2. `wespeaker_en_voxceleb_resnet34.onnx` extrai embeddings de voz (256-dim) via fbank 80-dim.
//! 3. Clustering aglomerativo adaptativo por distância de cosseno descobre automaticamente
//!    os locutores presentes sem exigir lista prévia de participantes.

use std::collections::BTreeMap;
use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;
use thiserror::Error;

use crate::adaptadores::audio::dsp::{normalizar_rms_segmento_ativo, TAXA_AMOSTRAGEM_HZ};
use crate::nucleo::pos_processamento::{normalizar_l2, similaridade_cosseno, TurnoDiarizado};

/// Erros da diarização ONNX.
#[derive(Debug, Error)]
pub enum ErroDiarizacao {
    #[error("falha no runtime ONNX de diarizacao: {0}")]
    Onnx(String),
    #[error("falha ao extrair fbank para embedding de voz: {0}")]
    Fbank(String),
}

/// Resultado da diarização: turnos temporais e vetor centróide L2 por `LOCUTOR_XX`.
#[derive(Debug, Clone)]
pub struct ResultadoDiarizacao {
    pub turnos: Vec<TurnoDiarizado>,
    pub centroides: BTreeMap<String, Vec<f32>>,
}

/// Motor unificado de diarização ONNX (Pyannote Segmentation 3.0 + WeSpeaker ResNet34).
pub struct DiarizadorOnnx {
    sessao_seg: Session,
    sessao_emb: Session,
}

impl DiarizadorOnnx {
    /// Carrega ambos os modelos ONNX locais (zero `HF_TOKEN`).
    pub fn carregar(caminho_seg: &Path, caminho_emb: &Path) -> Result<Self, ErroDiarizacao> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 6))
            .unwrap_or(4);

        let sessao_seg = Session::builder()
            .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?
            .with_intra_threads(threads)
            .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?
            .commit_from_file(caminho_seg)
            .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?;

        let sessao_emb = Session::builder()
            .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?
            .with_intra_threads(threads)
            .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?
            .commit_from_file(caminho_emb)
            .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?;

        Ok(Self {
            sessao_seg,
            sessao_emb,
        })
    }

    /// Executa segmentação + extração de embeddings + clustering adaptativo no áudio do sistema (16 kHz).
    pub fn diarizar(
        &mut self,
        audio_sistema_16k: &[f32],
        limiar_distancia_cluster: f32,
    ) -> Result<ResultadoDiarizacao, ErroDiarizacao> {
        const JANELA_SEG: usize = 10;
        const JANELA_AMOSTRAS: usize = JANELA_SEG * TAXA_AMOSTRAGEM_HZ as usize;
        const MIN_AMOSTRAS_EMB: usize = (0.45 * TAXA_AMOSTRAGEM_HZ as f64) as usize;
        const MAX_AMOSTRAS_EMB: usize = 6 * TAXA_AMOSTRAGEM_HZ as usize;

        if audio_sistema_16k.len() < MIN_AMOSTRAS_EMB {
            return Ok(ResultadoDiarizacao {
                turnos: Vec::new(),
                centroides: BTreeMap::new(),
            });
        }

        struct GrupoLocal {
            trechos: Vec<(f64, f64)>,
            embedding: Vec<f32>,
        }
        let mut segmentos_brutos: Vec<GrupoLocal> = Vec::new();
        let mut offset = 0usize;

        while offset < audio_sistema_16k.len() {
            let fim_disp = (offset + JANELA_AMOSTRAS).min(audio_sistema_16k.len());
            let mut janela = vec![0.0_f32; JANELA_AMOSTRAS];
            let len_real = fim_disp - offset;
            janela[..len_real].copy_from_slice(&audio_sistema_16k[offset..fim_disp]);

            let offset_seg = offset as f64 / f64::from(TAXA_AMOSTRAGEM_HZ);
            let duracao_real_seg = len_real as f64 / f64::from(TAXA_AMOSTRAGEM_HZ);

            let grupos_locais = {
                let input = Tensor::from_array(([1usize, 1usize, JANELA_AMOSTRAS], janela))
                    .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?;
                let outputs = self
                    .sessao_seg
                    .run(ort::inputs![input])
                    .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?;

                let (shape, dados) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?;

                if shape.len() == 3 {
                    let num_frames = shape[1] as usize;
                    let num_classes = shape[2] as usize;
                    let duracao_frame = JANELA_SEG as f64 / num_frames.max(1) as f64;
                    decodificar_powerset_pyannote(dados, num_frames, num_classes, duracao_frame)
                } else {
                    Vec::new()
                }
            };

            // Para cada locutor local detectado na janela de 10s, concatena todos os seus
            // trechos de fala para extrair 1 embedding robusto e estável (evita over-clustering).
            for intervalos_do_locutor in grupos_locais {
                let mut amostras_combinadas: Vec<f32> = Vec::new();
                let mut trechos_validos: Vec<(f64, f64)> = Vec::new();

                for (ini_loc, fim_loc) in intervalos_do_locutor {
                    if ini_loc >= duracao_real_seg {
                        continue;
                    }
                    let fim_clamped = fim_loc.min(duracao_real_seg);
                    let a_ini = offset + (ini_loc * f64::from(TAXA_AMOSTRAGEM_HZ)) as usize;
                    let a_fim = (offset + (fim_clamped * f64::from(TAXA_AMOSTRAGEM_HZ)) as usize)
                        .min(audio_sistema_16k.len());

                    if a_fim <= a_ini {
                        continue;
                    }
                    trechos_validos.push((offset_seg + ini_loc, offset_seg + fim_clamped));
                    if amostras_combinadas.len() < MAX_AMOSTRAS_EMB {
                        let restante = MAX_AMOSTRAS_EMB - amostras_combinadas.len();
                        let pegar = (a_fim - a_ini).min(restante);
                        amostras_combinadas
                            .extend_from_slice(&audio_sistema_16k[a_ini..a_ini + pegar]);
                    }
                }

                if amostras_combinadas.len() < MIN_AMOSTRAS_EMB || trechos_validos.is_empty() {
                    continue;
                }

                let recorte = normalizar_rms_segmento_ativo(&amostras_combinadas, 0.10);
                if let Ok(embedding) = self.extrair_embedding(&recorte) {
                    segmentos_brutos.push(GrupoLocal {
                        trechos: trechos_validos,
                        embedding,
                    });
                }
            }

            offset += JANELA_AMOSTRAS;
        }

        if segmentos_brutos.is_empty() {
            return Ok(ResultadoDiarizacao {
                turnos: Vec::new(),
                centroides: BTreeMap::new(),
            });
        }

        let embeddings: Vec<Vec<f32>> = segmentos_brutos
            .iter()
            .map(|g| g.embedding.clone())
            .collect();
        let (rotulos, centroides_clusters) =
            clusterizar_aglomerativo_cosseno(&embeddings, limiar_distancia_cluster);

        let mut turnos_brutos: Vec<TurnoDiarizado> = Vec::new();
        for (grupo, cluster_id) in segmentos_brutos.into_iter().zip(rotulos) {
            let locutor = format!("LOCUTOR_{cluster_id:02}");
            for (ini, fim) in grupo.trechos {
                turnos_brutos.push(TurnoDiarizado {
                    inicio_seg: ini,
                    fim_seg: fim,
                    locutor_id: locutor.clone(),
                });
            }
        }
        turnos_brutos.sort_by(|a, b| a.inicio_seg.total_cmp(&b.inicio_seg));

        let mut turnos: Vec<TurnoDiarizado> = Vec::with_capacity(turnos_brutos.len());
        for t in turnos_brutos {
            if let Some(ultimo) = turnos.last_mut() {
                if ultimo.locutor_id == t.locutor_id && t.inicio_seg - ultimo.fim_seg <= 0.40 {
                    ultimo.fim_seg = ultimo.fim_seg.max(t.fim_seg);
                    continue;
                }
            }
            turnos.push(t);
        }

        let centroides = centroides_clusters
            .into_iter()
            .enumerate()
            .map(|(idx, vet)| (format!("LOCUTOR_{idx:02}"), vet))
            .collect();

        Ok(ResultadoDiarizacao { turnos, centroides })
    }

    fn extrair_embedding(&mut self, amostras_16k: &[f32]) -> Result<Vec<f32>, ErroDiarizacao> {
        // O modelo `wespeaker_en_voxceleb_resnet34.onnx` declara `normalize_samples = 0`
        // nos metadados: espera escala PCM de 16 bits (`-32768.0..=32768.0`) no fbank Kaldi.
        let escala_pcm16: Vec<f32> = amostras_16k.iter().map(|&s| s * 32768.0).collect();
        let fbank = knf_rs::compute_fbank(&escala_pcm16)
            .map_err(|e| ErroDiarizacao::Fbank(e.to_string()))?;
        let (num_frames, num_bins) = fbank.dim();
        let dados_fbank: Vec<f32> = fbank.iter().copied().collect();

        let input = Tensor::from_array(([1usize, num_frames, num_bins], dados_fbank))
            .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?;
        let outputs = self
            .sessao_emb
            .run(ort::inputs![input])
            .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?;

        let (_, emb_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| ErroDiarizacao::Onnx(e.to_string()))?;
        Ok(normalizar_l2(emb_slice))
    }
}

/// Decodifica a saída powerset (7 classes) de `pyannote-segmentation-3.0`,
/// retornando os intervalos agrupados por locutor local (`spk 0, 1, 2`) dentro da janela de 10 s.
fn decodificar_powerset_pyannote(
    logits: &[f32],
    num_frames: usize,
    num_classes: usize,
    duracao_frame_seg: f64,
) -> Vec<Vec<(f64, f64)>> {
    let mut resultados = Vec::new();
    if num_classes < 4 || logits.len() < num_frames * num_classes {
        return resultados;
    }

    let mut por_locutor: [Vec<(f64, f64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut ativo_por_locutor = [None::<usize>; 3];
    for f in 0..num_frames {
        let base = f * num_classes;
        let fatia = &logits[base..base + num_classes];
        let melhor_classe = fatia
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);

        let ativos_agora = match melhor_classe {
            1 => [true, false, false],
            2 => [false, true, false],
            3 => [false, false, true],
            4 => [true, true, false],
            5 => [true, false, true],
            6 => [false, true, true],
            _ => [false, false, false],
        };

        for spk in 0..3 {
            match (ativo_por_locutor[spk], ativos_agora[spk]) {
                (None, true) => ativo_por_locutor[spk] = Some(f),
                (Some(ini), false) => {
                    if f.saturating_sub(ini) >= 8 {
                        por_locutor[spk]
                            .push((ini as f64 * duracao_frame_seg, f as f64 * duracao_frame_seg));
                    }
                    ativo_por_locutor[spk] = None;
                }
                _ => {}
            }
        }
    }

    for (spk, ini_opt) in ativo_por_locutor.into_iter().enumerate() {
        if let Some(ini) = ini_opt {
            if num_frames.saturating_sub(ini) >= 8 {
                por_locutor[spk].push((
                    ini as f64 * duracao_frame_seg,
                    num_frames as f64 * duracao_frame_seg,
                ));
            }
        }
    }

    for lista in por_locutor {
        let mut mesclada: Vec<(f64, f64)> = Vec::new();
        for (ini, fim) in lista {
            if let Some(ultimo) = mesclada.last_mut() {
                if ini - ultimo.1 <= 0.45 {
                    ultimo.1 = ultimo.1.max(fim);
                    continue;
                }
            }
            mesclada.push((ini, fim));
        }
        if !mesclada.is_empty() {
            resultados.push(mesclada);
        }
    }

    resultados.sort_by(|a, b| a[0].0.total_cmp(&b[0].0));
    resultados
}

/// Clustering aglomerativo adaptativo (average-linkage via centróide normalizado) por distância de cosseno.
/// Descobre automaticamente o número de locutores parando quando a menor distância supera `limiar_distancia`.
pub fn clusterizar_aglomerativo_cosseno(
    embeddings: &[Vec<f32>],
    limiar_distancia: f32,
) -> (Vec<usize>, Vec<Vec<f32>>) {
    if embeddings.is_empty() {
        return (Vec::new(), Vec::new());
    }

    struct Cluster {
        membros: Vec<usize>,
        centroide: Vec<f32>,
    }

    let mut clusters: Vec<Cluster> = embeddings
        .iter()
        .enumerate()
        .map(|(i, e)| Cluster {
            membros: vec![i],
            centroide: normalizar_l2(e),
        })
        .collect();

    loop {
        if clusters.len() <= 1 {
            break;
        }
        let mut melhor_par: Option<(usize, usize, f32)> = None;
        for i in 0..clusters.len() {
            for j in (i + 1)..clusters.len() {
                let dist =
                    1.0 - similaridade_cosseno(&clusters[i].centroide, &clusters[j].centroide);
                if melhor_par.is_none_or(|(_, _, d)| dist < d) {
                    melhor_par = Some((i, j, dist));
                }
            }
        }

        let Some((i, j, menor_dist)) = melhor_par else {
            break;
        };
        if menor_dist > limiar_distancia {
            break;
        }

        let removido = clusters.remove(j);
        clusters[i].membros.extend(removido.membros);
        let dim = embeddings[0].len();
        let mut soma = vec![0.0_f32; dim];
        for &m in &clusters[i].membros {
            for (acc, val) in soma.iter_mut().zip(embeddings[m].iter()) {
                *acc += *val;
            }
        }
        clusters[i].centroide = normalizar_l2(&soma);
    }

    // Ordena clusters pela primeira aparição temporal para numeração previsível (LOCUTOR_00, 01...)
    clusters.sort_by_key(|c| c.membros.iter().copied().min().unwrap_or(usize::MAX));

    let mut rotulos = vec![0usize; embeddings.len()];
    let mut centroides = Vec::with_capacity(clusters.len());
    for (cluster_idx, cluster) in clusters.into_iter().enumerate() {
        for m in cluster.membros {
            rotulos[m] = cluster_idx;
        }
        centroides.push(cluster.centroide);
    }

    (rotulos, centroides)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clustering_adaptativo_separa_tres_vozes_sem_saber_quantidade_previa() {
        let embs = vec![
            vec![1.0, 0.05, 0.0],
            vec![0.98, 0.10, 0.0],
            vec![0.0, 1.0, 0.04],
            vec![0.05, 0.99, 0.0],
            vec![0.0, 0.02, 1.0],
        ];
        let (rotulos, centroides) = clusterizar_aglomerativo_cosseno(&embs, 0.38);
        assert_eq!(centroides.len(), 3);
        assert_eq!(rotulos[0], rotulos[1]);
        assert_eq!(rotulos[2], rotulos[3]);
        assert_ne!(rotulos[0], rotulos[2]);
        assert_ne!(rotulos[0], rotulos[4]);
        assert_ne!(rotulos[2], rotulos[4]);
    }
}
