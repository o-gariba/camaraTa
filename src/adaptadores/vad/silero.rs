//! Detector de atividade de voz Silero VAD v5 (ONNX via `ort`).
//!
//! Implementa o buffer deslizante de contexto obrigatório do Silero v5:
//! `input = [64 amostras de contexto anterior + 512 amostras novas]` (`[1, 576]`),
//! mantendo o estado recorrente `state` (`[2, 1, 128]`) entre frames de 32 ms (16 kHz).

use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;
use thiserror::Error;

use crate::adaptadores::audio::dsp::TAXA_AMOSTRAGEM_HZ;

/// Erros de execução do Silero VAD ONNX.
#[derive(Debug, Error)]
pub enum ErroVad {
    #[error("falha ao inicializar ou executar ONNX Runtime no Silero VAD: {0}")]
    Onnx(String),
}

/// Trecho de fala contínua detectado pelo VAD em segundos e índices de amostra (16 kHz).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntervaloFala {
    pub inicio_amostra: usize,
    pub fim_amostra: usize,
    pub inicio_seg: f64,
    pub fim_seg: f64,
}

/// Parâmetros calibrados para reuniões VoIP.
#[derive(Debug, Clone, Copy)]
pub struct OpcoesVad {
    /// Probabilidade mínima de fala (`0.0..=1.0`) para abrir um segmento.
    pub limiar_fala: f32,
    /// Duração mínima de fala (segundos) para não descartar ruídos breves.
    pub duracao_min_fala_seg: f64,
    /// Silêncio mínimo (segundos) para encerrar um segmento.
    pub silencio_min_seg: f64,
    /// Margem de segurança adicionada antes e depois de cada fala (segundos).
    pub margem_seg: f64,
    /// Duração máxima de um bloco enviado ao Whisper (segundos, respeitando janela de 30 s).
    pub duracao_max_bloco_seg: f64,
}

impl Default for OpcoesVad {
    fn default() -> Self {
        Self {
            limiar_fala: 0.45,
            duracao_min_fala_seg: 0.25,
            silencio_min_seg: 0.45,
            margem_seg: 0.18,
            duracao_max_bloco_seg: 26.0,
        }
    }
}

/// Wrapper seguro sobre a sessão ONNX do Silero VAD v5.
pub struct SileroVad {
    sessao: Session,
}

impl SileroVad {
    /// Carrega o arquivo `silero_vad_v5.onnx` em CPU com baixa latência.
    pub fn carregar(caminho_modelo: &Path) -> Result<Self, ErroVad> {
        let sessao = Session::builder()
            .map_err(|e| ErroVad::Onnx(e.to_string()))?
            .with_intra_threads(2)
            .map_err(|e| ErroVad::Onnx(e.to_string()))?
            .commit_from_file(caminho_modelo)
            .map_err(|e| ErroVad::Onnx(e.to_string()))?;

        Ok(Self { sessao })
    }

    /// Detecta intervalos de fala ativa em áudio 16 kHz mono (`-1.0..=1.0`).
    pub fn detectar_fala(
        &mut self,
        audio_16k: &[f32],
        opcoes: OpcoesVad,
    ) -> Result<Vec<IntervaloFala>, ErroVad> {
        const CHUNK: usize = 512; // 32 ms a 16 kHz
        const CONTEXTO: usize = 64; // janela de contexto obrigatória do Silero v5
        const TAM_ESTADO: usize = 2 * 128;

        if audio_16k.len() < CHUNK {
            return Ok(Vec::new());
        }

        let mut contexto = [0.0_f32; CONTEXTO];
        let mut estado = vec![0.0_f32; TAM_ESTADO];
        let mut probs: Vec<f32> = Vec::with_capacity(audio_16k.len() / CHUNK + 1);

        let mut offset = 0usize;
        while offset < audio_16k.len() {
            let mut entrada = vec![0.0_f32; CONTEXTO + CHUNK];
            entrada[..CONTEXTO].copy_from_slice(&contexto);
            let disponivel = (audio_16k.len() - offset).min(CHUNK);
            entrada[CONTEXTO..CONTEXTO + disponivel]
                .copy_from_slice(&audio_16k[offset..offset + disponivel]);

            contexto.copy_from_slice(&entrada[CHUNK..]);

            let t_input = Tensor::from_array(([1usize, CONTEXTO + CHUNK], entrada))
                .map_err(|e| ErroVad::Onnx(e.to_string()))?;
            let t_state = Tensor::from_array(([2usize, 1usize, 128usize], estado.clone()))
                .map_err(|e| ErroVad::Onnx(e.to_string()))?;
            let t_sr = Tensor::from_array(([1usize], vec![i64::from(TAXA_AMOSTRAGEM_HZ)]))
                .map_err(|e| ErroVad::Onnx(e.to_string()))?;

            let outputs = self
                .sessao
                .run(ort::inputs![
                    "input" => t_input,
                    "state" => t_state,
                    "sr" => t_sr,
                ])
                .map_err(|e| ErroVad::Onnx(e.to_string()))?;

            let (_, prob_slice) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| ErroVad::Onnx(e.to_string()))?;
            probs.push(prob_slice.first().copied().unwrap_or(0.0));

            let (_, novo_estado) = outputs[1]
                .try_extract_tensor::<f32>()
                .map_err(|e| ErroVad::Onnx(e.to_string()))?;
            if novo_estado.len() == TAM_ESTADO {
                estado.copy_from_slice(novo_estado);
            }

            offset += CHUNK;
        }

        Ok(agrupar_probabilidades_em_intervalos(
            &probs,
            audio_16k.len(),
            CHUNK,
            opcoes,
        ))
    }
}

/// Converte a série temporal de probabilidades por frame em intervalos de fala limpos e limitados a <= 26 s.
pub fn agrupar_probabilidades_em_intervalos(
    probs: &[f32],
    total_amostras: usize,
    tamanho_frame: usize,
    opcoes: OpcoesVad,
) -> Vec<IntervaloFala> {
    let taxa = f64::from(TAXA_AMOSTRAGEM_HZ);
    let duracao_frame_seg = tamanho_frame as f64 / taxa;
    let frames_min_fala = (opcoes.duracao_min_fala_seg / duracao_frame_seg).ceil() as usize;
    let frames_min_silencio = (opcoes.silencio_min_seg / duracao_frame_seg).ceil() as usize;
    let amostras_margem = (opcoes.margem_seg * taxa).round() as usize;
    let max_amostras_bloco = (opcoes.duracao_max_bloco_seg * taxa).round() as usize;
    let limiar_fechar = (opcoes.limiar_fala - 0.15).max(0.15);

    let mut brutos: Vec<(usize, usize)> = Vec::new();
    let mut falando = false;
    let mut inicio_frame = 0usize;
    let mut frames_silencio = 0usize;

    for (idx, &p) in probs.iter().enumerate() {
        if !falando {
            if p >= opcoes.limiar_fala {
                falando = true;
                inicio_frame = idx;
                frames_silencio = 0;
            }
        } else if p < limiar_fechar {
            frames_silencio += 1;
            if frames_silencio >= frames_min_silencio {
                let fim_frame = idx + 1 - frames_silencio;
                if fim_frame.saturating_sub(inicio_frame) >= frames_min_fala {
                    brutos.push((inicio_frame, fim_frame));
                }
                falando = false;
                frames_silencio = 0;
            }
        } else {
            frames_silencio = 0;
        }
    }

    if falando {
        let fim_frame = probs.len();
        if fim_frame.saturating_sub(inicio_frame) >= frames_min_fala {
            brutos.push((inicio_frame, fim_frame));
        }
    }

    // Aplica margem e mescla intervalos sobrepostos/muito próximos
    let mut mesclados: Vec<(usize, usize)> = Vec::new();
    for (ini_f, fim_f) in brutos {
        let ini = (ini_f * tamanho_frame).saturating_sub(amostras_margem);
        let fim = (fim_f * tamanho_frame + amostras_margem).min(total_amostras);
        if let Some(ultimo) = mesclados.last_mut() {
            if ini <= ultimo.1 && (fim - ultimo.0) <= max_amostras_bloco {
                ultimo.1 = ultimo.1.max(fim);
                continue;
            }
        }
        mesclados.push((ini, fim));
    }

    // Subdivide blocos mais longos que `duracao_max_bloco_seg` no frame de menor probabilidade de fala
    let mut finais = Vec::new();
    for (mut ini, fim) in mesclados {
        while fim.saturating_sub(ini) > max_amostras_bloco {
            let alvo_ini = ini + (max_amostras_bloco * 7) / 10;
            let alvo_fim = (ini + max_amostras_bloco).min(fim);
            let frame_ini = (alvo_ini / tamanho_frame).min(probs.len().saturating_sub(1));
            let frame_fim = (alvo_fim / tamanho_frame).min(probs.len());

            let melhor_frame = (frame_ini..frame_fim)
                .min_by(|&a, &b| probs[a].total_cmp(&probs[b]))
                .unwrap_or(frame_fim.saturating_sub(1));

            let corte = ((melhor_frame + 1) * tamanho_frame).clamp(ini + tamanho_frame, fim);
            finais.push(IntervaloFala {
                inicio_amostra: ini,
                fim_amostra: corte,
                inicio_seg: ini as f64 / taxa,
                fim_seg: corte as f64 / taxa,
            });
            ini = corte;
        }
        if fim > ini {
            finais.push(IntervaloFala {
                inicio_amostra: ini,
                fim_amostra: fim,
                inicio_seg: ini as f64 / taxa,
                fim_seg: fim as f64 / taxa,
            });
        }
    }

    finais
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agrupa_frames_de_fala_e_subdivide_blocos_maiores_que_limite() {
        // 1000 frames * 32 ms = 32 segundos contínuos de fala
        let probs = vec![0.9_f32; 1000];
        let intervalos =
            agrupar_probabilidades_em_intervalos(&probs, 1000 * 512, 512, OpcoesVad::default());

        assert!(intervalos.len() >= 2, "bloco de 32s deve ser subdividido");
        for iv in &intervalos {
            assert!(iv.fim_seg - iv.inicio_seg <= 26.5);
        }
    }

    #[test]
    fn ignora_ruido_muito_curto_e_silencio() {
        let mut probs = vec![0.05_f32; 100];
        probs[10] = 0.8;
        probs[11] = 0.8; // apenas 64 ms (< 250 ms)
        let intervalos =
            agrupar_probabilidades_em_intervalos(&probs, 100 * 512, 512, OpcoesVad::default());
        assert!(intervalos.is_empty());
    }
}
