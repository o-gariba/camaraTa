//! Adaptador de transcrição local via `whisper.cpp` (`whisper-rs`, Vulkan/CPU).
//!
//! Utiliza `ggml-large-v3-turbo-q5_0.bin`, timestamps nativos sem `wav2vec2`,
//! pontuação de confiança por palavra (para `camaraTa revisar`) e `initial_prompt`
//! alimentado automaticamente pelo vocabulário aprendido.

use std::path::Path;

use thiserror::Error;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use crate::adaptadores::audio::dsp::normalizar_rms_segmento_ativo;
use crate::adaptadores::vad::silero::IntervaloFala;
use crate::nucleo::dominio::{PalavraTranscrita, SegmentoFala};

/// Erros do motor `whisper.cpp`.
#[derive(Debug, Error)]
pub enum ErroAsr {
    #[error("falha ao carregar ou executar whisper.cpp: {0}")]
    Whisper(String),
}

/// Motor `whisper.cpp` mantido em memória uma única vez para transcrever ambos os canais.
pub struct MotorWhisperCpp {
    ctx: WhisperContext,
    threads: i32,
}

impl MotorWhisperCpp {
    /// Carrega o modelo GGML selecionando automaticamente a melhor GPU Vulkan (discreta > integrada)
    /// e silenciando logs internos verbosos do `whisper.cpp`.
    pub fn carregar(caminho_modelo: &Path) -> Result<Self, ErroAsr> {
        whisper_rs::install_logging_hooks();

        let mut ctx_params = WhisperContextParameters::default();
        #[cfg(feature = "vulkan")]
        {
            let dispositivos = whisper_rs::vulkan::list_devices();
            let candidatos: Vec<(i32, &str, usize)> = dispositivos
                .iter()
                .map(|d| (d.id, d.name.as_str(), d.vram.total))
                .collect();
            if let Some(id_escolhido) = selecionar_indice_gpu_vulkan(&candidatos) {
                if let Some(dev) = dispositivos.iter().find(|d| d.id == id_escolhido) {
                    eprintln!(
                        "      GPU Vulkan selecionada: #{} {} ({:.0} MiB VRAM)",
                        dev.id,
                        dev.name,
                        dev.vram.total as f64 / 1_048_576.0
                    );
                }
                ctx_params.use_gpu(true);
                ctx_params.gpu_device(id_escolhido);
                ctx_params.flash_attn(true);
            } else {
                ctx_params.use_gpu(false);
            }
        }
        #[cfg(not(feature = "vulkan"))]
        {
            ctx_params.use_gpu(false);
        }

        let ctx = WhisperContext::new_with_params(
            caminho_modelo.to_str().ok_or_else(|| {
                ErroAsr::Whisper("caminho do modelo nao e UTF-8 valido".to_string())
            })?,
            ctx_params,
        )
        .map_err(|e| ErroAsr::Whisper(e.to_string()))?;

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8) as i32)
            .unwrap_or(4);

        Ok(Self { ctx, threads })
    }

    /// Transcreve apenas os intervalos de fala ativa detectados pelo Silero VAD,
    /// normalizando cada trecho e devolvendo timestamps globais + confiança por palavra.
    pub fn transcrever_intervalos(
        &self,
        audio_16k: &[f32],
        intervalos: &[IntervaloFala],
        idioma: &str,
        locutor_padrao: &str,
        prompt_inicial: Option<&str>,
    ) -> Result<Vec<SegmentoFala>, ErroAsr> {
        if intervalos.is_empty() {
            return Ok(Vec::new());
        }

        let mut state = self
            .ctx
            .create_state()
            .map_err(|e| ErroAsr::Whisper(e.to_string()))?;
        let mut saida = Vec::new();

        for iv in intervalos {
            let fim = iv.fim_amostra.min(audio_16k.len());
            if fim <= iv.inicio_amostra + 1600 {
                continue;
            }

            let trecho_norm =
                normalizar_rms_segmento_ativo(&audio_16k[iv.inicio_amostra..fim], 0.10);

            let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
            params.set_n_threads(self.threads);
            params.set_language(Some(idioma));
            params.set_translate(false);
            params.set_token_timestamps(true);
            params.set_suppress_blank(true);
            params.set_suppress_nst(true);
            params.set_no_speech_thold(0.60);
            params.set_print_special(false);
            params.set_print_progress(false);
            params.set_print_realtime(false);
            params.set_print_timestamps(false);
            if let Some(prompt) = prompt_inicial {
                params.set_initial_prompt(prompt);
            }

            state
                .full(params, &trecho_norm)
                .map_err(|e| ErroAsr::Whisper(e.to_string()))?;

            for seg in state.as_iter() {
                if seg.no_speech_probability() > 0.78 {
                    continue;
                }
                let texto = seg
                    .to_str_lossy()
                    .map(|c| c.trim().to_string())
                    .unwrap_or_default();
                if texto.is_empty() || eh_alucinacao_comum(&texto) {
                    continue;
                }

                let inicio_local = seg.start_timestamp() as f64 * 0.01;
                let fim_local = seg.end_timestamp() as f64 * 0.01;
                let inicio_global = iv.inicio_seg + inicio_local;
                let fim_global = (iv.inicio_seg + fim_local).max(inicio_global + 0.05);

                let palavras = extrair_palavras_com_confianca(&seg);
                let conf_media = if palavras.is_empty() {
                    Some((1.0 - seg.no_speech_probability()).clamp(0.0, 1.0))
                } else {
                    let soma: f32 = palavras.iter().map(|p| p.confianca).sum();
                    Some(soma / palavras.len() as f32)
                };

                saida.push(SegmentoFala {
                    inicio_seg: inicio_global,
                    fim_seg: fim_global,
                    locutor_id: locutor_padrao.to_string(),
                    texto,
                    confianca: conf_media,
                    palavras,
                });
            }
        }

        Ok(saida)
    }
}

/// Agrupa subword tokens do Whisper em palavras completas mantendo a menor/média confiança.
fn extrair_palavras_com_confianca(seg: &whisper_rs::WhisperSegment<'_>) -> Vec<PalavraTranscrita> {
    let mut palavras: Vec<PalavraTranscrita> = Vec::new();
    let mut atual_texto = String::new();
    let mut atual_probs: Vec<f32> = Vec::new();

    let finalizar =
        |texto: &mut String, probs: &mut Vec<f32>, dest: &mut Vec<PalavraTranscrita>| {
            let limpo = texto.trim();
            if !limpo.is_empty() && !probs.is_empty() {
                let media = probs.iter().sum::<f32>() / probs.len() as f32;
                dest.push(PalavraTranscrita {
                    texto: limpo.to_string(),
                    confianca: media.clamp(0.0, 1.0),
                });
            }
            texto.clear();
            probs.clear();
        };

    for i in 0..seg.n_tokens() {
        let Some(tok) = seg.get_token(i) else {
            continue;
        };
        let Ok(raw) = tok.to_str_lossy() else {
            continue;
        };
        // Ignora tokens especiais do Whisper ([_BEG_], [_TT_123], etc.)
        if raw.starts_with("[_") && raw.ends_with(']') {
            continue;
        }
        let prob = tok.token_probability();
        if raw.starts_with(' ') || raw.starts_with('\n') {
            finalizar(&mut atual_texto, &mut atual_probs, &mut palavras);
            atual_texto.push_str(raw.trim_start());
            if !raw.trim().is_empty() {
                atual_probs.push(prob);
            }
        } else {
            atual_texto.push_str(&raw);
            if !raw.trim().is_empty() {
                atual_probs.push(prob);
            }
        }
    }
    finalizar(&mut atual_texto, &mut atual_probs, &mut palavras);
    palavras
}

fn eh_alucinacao_comum(texto: &str) -> bool {
    let lower = texto.trim().to_lowercase();
    matches!(
        lower.as_str(),
        "legendas pela comunidade amara.org"
            | "obrigado por assistir"
            | "obrigado por assistir."
            | "obrigado."
            | "obrigada."
            | "."
            | "..."
    )
}

/// Seleciona a melhor GPU Vulkan disponível priorizando GPUs dedicadas (NVIDIA/AMD/Arc)
/// sobre GPUs integradas (Intel UHD/Iris) e ignorando renderizadores de software (`llvmpipe`).
pub fn selecionar_indice_gpu_vulkan(dispositivos: &[(i32, &str, usize)]) -> Option<i32> {
    dispositivos
        .iter()
        .filter(|(_, nome, _)| {
            let n = nome.to_ascii_lowercase();
            !n.contains("llvmpipe") && !n.contains("lavapipe") && !n.contains("swiftshader")
        })
        .max_by_key(|(_, nome, vram)| {
            let n = nome.to_ascii_lowercase();
            let prioridade: u8 = if n.contains("nvidia")
                || n.contains("geforce")
                || n.contains("rtx")
                || n.contains("gtx")
                || n.contains("quadro")
                || n.contains("radeon rx")
                || n.contains("arc")
            {
                2
            } else {
                1
            };
            (prioridade, *vram)
        })
        .map(|(id, _, _)| *id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prioriza_gpu_nvidia_dedicada_sobre_intel_integrada() {
        let lista = [
            (0, "Intel(R) UHD Graphics 630 (CFL GT2)", 6_000_000_000),
            (1, "NVIDIA GeForce GTX 1650", 4_294_967_296),
        ];
        assert_eq!(selecionar_indice_gpu_vulkan(&lista), Some(1));
    }

    #[test]
    fn ignora_llvmpipe_e_usa_gpu_integrada_quando_unica_disponivel() {
        let lista = [
            (0, "llvmpipe (LLVM 19.1, 256 bits)", 8_000_000_000),
            (1, "Intel(R) Iris(R) Xe Graphics", 4_000_000_000),
        ];
        assert_eq!(selecionar_indice_gpu_vulkan(&lista), Some(1));
    }
}
